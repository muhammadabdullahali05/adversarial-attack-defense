"""Adversarial ML Lab: Streamlit app (entry point: website/streamlit_app.py).

The machine-learning code lives in app/ml.py (models, FGSM, PGD, defenses, Grad-CAM) and
app/report.py (PDF). This file is the user interface; ui/ holds the design system and charts.
"""
import hashlib
import io
import json
import os
import re
import sys
import time

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from app import ml  # noqa: E402
from app.report import build_pdf  # noqa: E402
from ui import charts  # noqa: E402
from ui import components as ui  # noqa: E402
from ui.theme import chart_palette, inject_css, palette  # noqa: E402

# The free Streamlit Cloud server has a small CPU share; more threads only slow PyTorch down.
torch.set_num_threads(2)

st.set_page_config(page_title="Adversarial ML Lab", page_icon="🔲", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={})

GITHUB_URL = ""  # set to your repository URL to show a GitHub button in the nav bar
NAMES = {"normal": "Standard model", "robust": "Robust model"}
ATTACKS = {"FGSM": "fgsm", "PGD": "pgd", "Random noise": "noise"}
ATTACK_HELP = {
    "FGSM": "Fast Gradient Sign Method: one step that moves every pixel by ε in the direction that hurts the model most.",
    "PGD": "Projected Gradient Descent: 10 smaller FGSM-style steps, kept within ε. Stronger than FGSM.",
    "Random noise": "Random ±ε noise of the same size. A baseline that shows random changes barely matter.",
}
DEFENSES = {"None": "none", "JPEG compression": "jpeg", "Light blur": "blur"}
DEFENSE_HELP = {
    "None": "The model sees the attacked image as it is.",
    "JPEG compression": "The attacked image is saved as JPEG (quality 60) before the model sees it. This washes out some noise.",
    "Light blur": "A light Gaussian blur (radius 0.6) is applied before the model sees it.",
}
DEFAULTS = {"mode": "Attack image", "attack": "FGSM", "eps": 8, "defense": "None"}
SWEEP_EPS = [0, 2, 4, 6, 8, 10, 12, 14, 16]
SAMPLES_DIR = os.path.join(HERE, "assets", "samples")
METRICS_PATH = os.path.join(HERE, "assets", "metrics.json")  # written by tools/metrics.py
CLASS_LIST = ", ".join(ml.CLASSES)
LOW_CONF = 0.5  # below this, warn that the picture may not be one of the 10 classes
METRIC_TESTS = {"clean": "Clean", "fgsm": "FGSM ε=8", "pgd": "PGD ε=8", "pgd+jpeg": "PGD ε=8 + JPEG"}

# Fixed benchmark: accuracy on 1,000 random CIFAR-10 test images (seed 0), white-box attacks, ε in 1/255.
BENCH = pd.DataFrame([
    ("Standard model", "Clean", 92.6), ("Robust model", "Clean", 84.6),
    ("Standard model", "FGSM ε=8", 5.3), ("Robust model", "FGSM ε=8", 49.6),
    ("Standard model", "PGD ε=8", 0.0), ("Robust model", "PGD ε=8", 38.8),
], columns=["Model", "Test", "Accuracy"])
JPEG_BENCH = pd.DataFrame([
    ("Standard model", "PGD ε=8, no defense", 0.0), ("Robust model", "PGD ε=8, no defense", 38.8),
    ("Standard model", "PGD ε=8 + JPEG", 38.6), ("Robust model", "PGD ε=8 + JPEG", 46.4),
], columns=["Model", "Test", "Accuracy"])

T = palette()        # CSS variables for custom HTML (follow light/dark instantly)
CT = chart_palette()  # fixed colours for charts that read well in both modes
inject_css()


# ---------------------------------------------------------------- state
def init_state():
    s = st.session_state
    s.setdefault("page", "Playground")
    s.setdefault("cfg", dict(DEFAULTS))
    s.setdefault("history", [])
    s.setdefault("result", None)
    s.setdefault("source", None)        # ("sample", file) or ("upload", sha1)
    s.setdefault("last_upload", None)


init_state()
ss = st.session_state


# ---------------------------------------------------------------- compute (cached)
@st.cache_resource(show_spinner=False)
def load_models():
    return ml.get_models()


@st.cache_data(show_spinner=False)
def load_samples():
    path = os.path.join(SAMPLES_DIR, "manifest.json")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    out = []
    for it in items:
        fp = os.path.join(SAMPLES_DIR, it["file"])
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                out.append({**it, "bytes": f.read()})
    return out


@st.cache_data(show_spinner=False)
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False, max_entries=32)
def run_attack(data: bytes, attack: str, eps: int, defense: str):
    load_models()
    return ml.analyze(ml.load_image(data), attack, eps, defense)


def _batched_sweep(m, x, y, attack, defense):
    """Confidence in the first answer for every ε in one batch. PGD uses 5 steps here to stay fast."""
    n = len(SWEEP_EPS)
    X, Y = x.repeat(n, 1, 1, 1), y.repeat(n)
    e = torch.tensor(SWEEP_EPS, dtype=X.dtype).view(-1, 1, 1, 1) / 255
    if attack == "pgd":
        xa = (X + torch.empty_like(X).uniform_(-1, 1) * e).clamp(0, 1)
        for _ in range(5):
            xa.requires_grad_(True)
            g, = torch.autograd.grad(F.cross_entropy(m(xa), Y), xa)
            xa = torch.min(torch.max(xa.detach() + (e / 2.5) * g.sign(), X - e), X + e).clamp(0, 1)
    elif attack == "fgsm":
        Xg = X.clone().requires_grad_(True)
        g, = torch.autograd.grad(F.cross_entropy(m(Xg), Y), Xg)
        xa = (X + e * g.sign()).clamp(0, 1)
    else:
        xa = (X + e * torch.randint(0, 2, X.shape, dtype=X.dtype).mul(2).sub(1)).clamp(0, 1)
    xa = torch.cat([ml.defend(xa[i:i + 1], defense) for i in range(n)])
    with torch.no_grad():
        p = F.softmax(m(xa), 1)
    return {"conf": [round(float(v), 4) for v in p[:, y.item()]],
            "flipped": [bool(v) for v in (p.argmax(1) != y).tolist()]}


@st.cache_data(show_spinner=False, max_entries=32)
def run_sweep(data: bytes, attack: str, defense: str):
    models = load_models()
    x = ml.load_image(data)
    out = {"eps": SWEEP_EPS}
    for key, m in models.items():
        with torch.no_grad():
            y = ml.probs(m, x).argmax().view(1)
        out[key] = _batched_sweep(m, x, y, attack, defense)
    return out


@st.cache_data(show_spinner=False, max_entries=8)
def make_pdf(data: bytes, attack: str, eps: int, defense: str, filename: str):
    return build_pdf(run_attack(data, attack, eps, defense), run_sweep(data, attack, defense), filename)


@st.cache_data(show_spinner=False, max_entries=8)
def noise_vs_fgsm(data: bytes):
    """Learn page: the standard model's confidence under random noise vs FGSM of the same size."""
    m = load_models()["normal"]
    x = ml.load_image(data)
    with torch.no_grad():
        y = ml.probs(m, x).argmax().view(1)
    rows = []
    for name, attack in (("Random noise", "noise"), ("FGSM (adversarial)", "fgsm")):
        sw = _batched_sweep(m, x, y, attack, "none")
        rows += [{"Noise": name, "ε": e, "Confidence": c * 100} for e, c in zip(SWEEP_EPS, sw["conf"])]
    return pd.DataFrame(rows), ml.CLASSES[int(y)]


# ---------------------------------------------------------------- helpers
def sha(data):
    return hashlib.sha1(data).hexdigest()


def current_image():
    """Returns (bytes, display name, true label or None, source kind)."""
    src = ss.source
    samples = load_samples()
    if src and src[0] == "upload" and ss.get("upload_bytes"):
        return ss.upload_bytes, ss.upload_name, None, "upload"
    if samples:
        pick = next((s for s in samples if src and src[0] == "sample" and s["file"] == src[1]), samples[0])
        ss.source = ("sample", pick["file"])
        return pick["bytes"], pick["file"], pick["label"], "sample"
    return None, None, None, None


def summary_text(res, test, true_label):
    n, b = res["models"]["normal"], res["models"]["robust"]
    if test:
        if n["clean_label"] == b["clean_label"]:
            s = f"Both models predict <b>{ui.esc(n['clean_label'])}</b>."
        else:
            s = (f"The models disagree: the standard model predicts <b>{ui.esc(n['clean_label'])}</b>, the robust model "
                 f"<b>{ui.esc(b['clean_label'])}</b>. If this picture was attacked somewhere else, a disagreement like this "
                 f"often means the standard model was fooled.")
        if true_label:
            right = [NAMES[k] for k, m in res["models"].items() if m["clean_label"] == true_label]
            s += f" The true class is <b>{true_label}</b>; " + (
                f"{' and '.join(right).lower()} {'is' if len(right) == 1 else 'are'} correct." if right else "neither model is correct.")
        return s
    parts = []
    for k, m in res["models"].items():
        if m["flipped"]:
            parts.append(f"the {NAMES[k].lower()} changed its answer from <b>{ui.esc(m['clean_label'])}</b> to "
                         f"<b>{ui.esc(m['attacked_label'])}</b>")
        else:
            parts.append(f"the {NAMES[k].lower()} kept <b>{ui.esc(m['clean_label'])}</b> "
                         f"({ui.pct(m['clean_conf'])} → {ui.pct(max(m['clean_conf'] - m['conf_drop'], 0))} confidence)")
    d = f" with {res['defense_name'].lower()} as a defense" if res["defense"] != "none" else ""
    s = f"After a <b>{res['attack_name']}</b> attack at ε = {res['eps']}/255{d}, " + "; ".join(parts) + "."
    if res["attack"] == "noise":
        s += " Random noise is not aimed at the model, so it usually changes little."
    return s


def comparison_table(res, test, true_label):
    rows = []
    for k, m in res["models"].items():
        new_label = m["clean_label"] if test else m["attacked_label"]
        new_conf = m["clean_conf"] if test else m["attacked_conf"]
        row = {"Model": NAMES[k], "Original prediction": m["clean_label"], "Original confidence": m["clean_conf"] * 100}
        if not test:
            row.update({"Adversarial prediction": m["attacked_label"], "New confidence": new_conf * 100,
                        "Prediction change": "Changed" if m["flipped"] else "Unchanged"})
        if true_label:
            row["Outcome"] = ("Correct" if new_label == true_label else "Wrong") + f" (true: {true_label})"
        rows.append(row)
    return pd.DataFrame(rows)


def record_history(res, test, true_label, name):
    n, b = res["models"]["normal"], res["models"]["robust"]
    ss.history.append({
        "#": len(ss.history) + 1, "Time": time.strftime("%H:%M:%S"), "Image": name,
        "Mode": "Test as-is" if test else "Attack", "Attack": "-" if test else res["attack_name"],
        "ε": "-" if test else f"{res['eps']}/255", "Defense": "-" if test else res["defense_name"],
        "True class": true_label or "unknown",
        "Standard": n["clean_label"] if test else f"{n['clean_label']} → {n['attacked_label']}",
        "Standard changed": "-" if test else ("yes" if n["flipped"] else "no"),
        "Standard final conf. %": round((n["clean_conf"] if test else n["attacked_conf"]) * 100, 1),
        "Robust": b["clean_label"] if test else f"{b['clean_label']} → {b['attacked_label']}",
        "Robust changed": "-" if test else ("yes" if b["flipped"] else "no"),
        "Robust final conf. %": round((b["clean_conf"] if test else b["attacked_conf"]) * 100, 1),
        "_drop": None if test else {"normal": n["conf_drop"], "robust": b["conf_drop"]},
    })
    ss.history = ss.history[-25:]


def results_json(res, sw, test, true_label, name):
    out = {k: v for k, v in res.items() if k != "images"}
    out.update({"image": name, "mode": "test-as-is" if test else "attack", "true_label": true_label,
                "strength_sweep": sw})
    return json.dumps(out, indent=2)


# ---------------------------------------------------------------- nav bar
@st.dialog("How it works")
def how_it_works():
    st.markdown(
        "1. **Pick an image**: a CIFAR-10 sample or your own photo of a plane, car, bird, cat, deer, dog, frog, "
        "horse, ship or truck. It is shrunk to 32×32 pixels, the size the models were trained on.\n"
        "2. **Choose an attack**: FGSM or PGD change every pixel by at most ε (8/255 is about 3% of the brightness "
        "range). Random noise of the same size is a baseline.\n"
        "3. **Run it**: each model gets its **own** adversarial image, built from its own gradients (a white-box "
        "attack). You then see both predictions before and after, where each model looks (Grad-CAM), and how "
        "confidence falls as ε grows.\n"
        "4. **Test as-is** skips the attack: both models just classify the image, which is useful for an image "
        "that was already attacked somewhere else.")
    st.caption("All predictions and confidences on this page come from the two models running live on your image.")


nav_l, nav_m, nav_r = st.columns([1.3, 2.2, 1], vertical_alignment="center")
with nav_l:
    st.markdown(f'<div class="nav">{ui.logo(T["accent"])}<span class="brand">Adversarial ML Lab'
                f'<small>CIFAR-10</small></span></div>', unsafe_allow_html=True)
with nav_m:
    page = st.segmented_control("Page", ["Playground", "Model Results", "Learn"], key="page",
                                label_visibility="collapsed") or "Playground"
with nav_r:
    if GITHUB_URL:
        c1, c2 = st.columns(2)
        c2.link_button("GitHub", GITHUB_URL, icon=":material/code:", width="stretch")
    else:
        c1 = st.container()
    if c1.button("How it works", icon=":material/help:", width="stretch"):
        how_it_works()
st.markdown('<div class="hr"></div>', unsafe_allow_html=True)


# ================================================================ PLAYGROUND
def pick_sample():
    if ss.get("w_sample"):
        ss.source = ("sample", ss.w_sample)


def reset_settings():
    mode = ss.cfg["mode"]
    ss.cfg = dict(DEFAULTS, mode=mode)
    for w, c in (("w_attack", "attack"), ("w_eps", "eps"), ("w_def", "defense")):
        ss[w] = DEFAULTS[c]


def playground():
    st.markdown('<div class="page-head"><h1>Image Attack Simulator</h1>'
                '<p>Compare two image classifiers before and after small pixel changes.</p></div>',
                unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1, 1], gap="large")

    # ---------- left: image selection
    with left:
        with st.container(border=True):
            st.markdown('<p class="eyebrow">1 · Image</p>', unsafe_allow_html=True)
            up = st.file_uploader("Upload an image (PNG, JPG or WebP, up to 8 MB)", type=["png", "jpg", "jpeg", "webp"],
                                  key="uploader")
            st.caption(f"The models only know the 10 CIFAR-10 classes: {CLASS_LIST}. A picture of anything "
                       "else, such as a sheep or a person, is still given the closest of these 10 labels.")
            if up is not None:
                raw = up.getvalue()
                if len(raw) > 8 * 1024 * 1024:
                    st.error("That file is larger than 8 MB. Please choose a smaller image.")
                else:
                    h = sha(raw)
                    if ss.last_upload != h:  # a new upload replaces the current image
                        try:
                            Image.open(io.BytesIO(raw)).verify()
                            ss.last_upload, ss.upload_bytes, ss.upload_name = h, raw, up.name
                            ss.source = ("upload", h)
                        except Exception:
                            st.error("This file could not be read as an image. Try a PNG or JPG.")
            data, name, true_label, kind = current_image()
            if data is None:
                st.info("Upload an image to start.")
                return
            img = Image.open(io.BytesIO(data)).convert("RGB")
            pc, mc = st.columns([1.15, 1], vertical_alignment="center")
            with pc:
                st.image(img.resize((256, 256), Image.NEAREST) if max(img.size) <= 64 else img, width="stretch")
            with mc:
                lab = f"{true_label} (verified label)" if true_label else "unknown"
                st.markdown(
                    '<div class="meta" style="flex-direction:column;align-items:flex-start">'
                    + ui.tag("Source", "CIFAR-10 test image" if kind == "sample" else "Your upload")
                    + ui.tag("Original size", f"{img.size[0]}×{img.size[1]}")
                    + ui.tag("Model input", "32×32")
                    + ui.tag("True class", lab) + "</div>", unsafe_allow_html=True)
                if kind == "upload" and load_samples():
                    if st.button("Use a sample instead", icon=":material/photo_library:"):
                        ss.source = ("sample", load_samples()[0]["file"])
                        st.rerun()
            samples = load_samples()
            if samples:
                st.markdown('<p class="eyebrow" style="margin-top:10px">Samples from the CIFAR-10 test set</p>',
                            unsafe_allow_html=True)
                st.markdown('<div class="thumbs">' + "".join(
                    f'<div class="{"on" if kind == "sample" and sm["file"] == name else ""}">'
                    f'<img src="{ui.pil_to_data_uri(Image.open(io.BytesIO(sm["bytes"])).convert("RGB").resize((96, 96), Image.NEAREST))}" '
                    f'alt="{ui.esc(sm["label"])}"></div>'
                    for sm in samples) + "</div>", unsafe_allow_html=True)
                ss.w_sample = name if kind == "sample" else None
                st.pills("Choose a sample", [sm["file"] for sm in samples], key="w_sample", on_change=pick_sample,
                         format_func=lambda f: next(sm["label"] for sm in samples if sm["file"] == f),
                         label_visibility="collapsed")

    # ---------- right: experiment configuration (values kept in ss.cfg, so they survive mode switches)
    cfg = ss.cfg
    with right:
        with st.container(border=True):
            st.markdown('<p class="eyebrow">2 · Experiment</p>', unsafe_allow_html=True)
            ss.setdefault("w_mode", cfg["mode"])  # restore after the widget was hidden
            cfg["mode"] = st.segmented_control("Mode", ["Attack image", "Test as-is"], key="w_mode") or cfg["mode"]
            test = cfg["mode"] == "Test as-is"
            if test:
                st.markdown("Both models classify the image **exactly as it is**. Nothing is added. Use this to check "
                            "an image that may already have been attacked somewhere else.")
                st.caption("Your attack settings are kept and come back when you switch to Attack image.")
            else:
                ss.setdefault("w_attack", cfg["attack"])  # restore after the widget was hidden
                cfg["attack"] = st.segmented_control("Attack", list(ATTACKS), key="w_attack") or cfg["attack"]
                st.caption(ATTACK_HELP[cfg["attack"]])
                ss.setdefault("w_eps", cfg["eps"])  # restore after the widget was hidden
                cfg["eps"] = st.slider("Attack strength ε", 0, 16, key="w_eps", format="%d/255",
                                       help="The most any single pixel may change, out of 255.")
                st.caption(f"ε = **{cfg['eps']}/255**, so each pixel moves by at most {cfg['eps'] / 255 * 100:.1f}% "
                           f"of its brightness range." + (" At 0 nothing is changed." if cfg["eps"] == 0 else ""))
                ss.setdefault("w_def", cfg["defense"])  # restore after the widget was hidden
                cfg["defense"] = st.selectbox("Input defense", list(DEFENSES), key="w_def")
                st.caption(DEFENSE_HELP[cfg["defense"]])

            attack = "fgsm" if test else ATTACKS[cfg["attack"]]
            eps = 0 if test else cfg["eps"]
            defense = "none" if test else DEFENSES[cfg["defense"]]
            key = (sha(data), attack, eps, defense, test)
            have = ss.result is not None and ss.result["key"] == key

            b1, b2 = st.columns([2.2, 1])
            run = b1.button("Analyze image" if test else "Run attack", type="primary", width="stretch",
                            icon=":material/play_arrow:", disabled=have,
                            help="These results are already shown below." if have else None)
            b2.button("Reset", width="stretch", icon=":material/restart_alt:", on_click=reset_settings,
                      help="Reset the settings to FGSM, ε = 8/255, no defense")
            st.caption("Each model is attacked with its own adversarial image (white-box). "
                       "Runs take a few seconds on the free server.")

    if run and not have:
        try:
            with st.status("Running the experiment…", expanded=False) as status:
                t0 = time.time()
                status.update(label="Loading the models…")
                load_models()
                status.update(label=("Classifying the image with both models…" if test
                                     else f"Building a {cfg['attack']} attack for each model…"))
                res = run_attack(data, attack, eps, defense)
                sw = None
                if not test:
                    status.update(label="Measuring confidence at every attack strength…")
                    sw = run_sweep(data, attack, defense)
                status.update(label=f"Done in {time.time() - t0:.1f} s", state="complete")
            ss.result = {"key": key, "res": res, "sw": sw, "test": test, "true": true_label, "name": name,
                         "attack": attack, "eps": eps, "defense": defense, "data": data}
            record_history(res, test, true_label, name)
            st.rerun()  # redraw so the Run button shows as up to date
        except Exception as e:  # show a readable message instead of a traceback
            st.error(f"Something went wrong while running the models: {e}")
            return

    r = ss.result
    if r is None:
        st.info("Pick an image and press **Run attack** to see the results here.")
        return
    if r["key"] != key:
        st.warning("These results are from your previous settings or image. Press "
                   f"**{'Analyze image' if test else 'Run attack'}** to update them.", icon=":material/history:")
    show_results(r)
    show_history()


def show_results(r):
    res, sw, test, true_label = r["res"], r["sw"], r["test"], r["true"]
    I = res["images"]
    st.markdown('<div class="hr" style="margin-top:1.2rem"></div>', unsafe_allow_html=True)
    head_l, head_r = st.columns([2, 1.4], vertical_alignment="center")
    head_l.markdown('<span class="badge-live">Your experiment</span>', unsafe_allow_html=True)
    head_l.markdown("### Results")
    meta = [ui.tag("Image", r["name"]), ui.tag("Mode", "Test as-is" if test else "Attack")]
    if not test:
        meta += [ui.tag("Attack", res["attack_name"]), ui.tag("ε", f"{res['eps']}/255"),
                 ui.tag("Defense", res["defense_name"])]
    meta.append(ui.tag("True class", true_label or "unknown"))
    head_r.markdown('<div class="meta" style="justify-content:flex-end">' + "".join(meta) + "</div>",
                    unsafe_allow_html=True)

    st.markdown(f'<div class="summary">{summary_text(res, test, true_label)}</div>', unsafe_allow_html=True)
    st.write("")
    a, b = st.columns(2)
    a.markdown(ui.model_card(NAMES["normal"], T["standard"], res["models"]["normal"], test, true_label), unsafe_allow_html=True)
    b.markdown(ui.model_card(NAMES["robust"], T["robust"], res["models"]["robust"], test, true_label), unsafe_allow_html=True)
    if not true_label:
        st.caption("The true class of an uploaded image is unknown, so the app says whether a prediction changed, "
                   "not whether it is right. The models can only answer with one of the 10 CIFAR-10 classes.")
        low = [NAMES[k].lower() for k, m in res["models"].items() if m["clean_conf"] < LOW_CONF]
        if low:
            st.info(f"The {' and the '.join(low)} {'is' if len(low) == 1 else 'are'} less than "
                    f"{LOW_CONF:.0%} sure about this picture. That often means it shows something outside the 10 "
                    f"classes the models know ({CLASS_LIST}), so the label is only the closest guess.",
                    icon=":material/info:")

    st.markdown("#### Comparison")
    df = comparison_table(res, test, true_label)
    conf_cfg = st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"Original confidence": conf_cfg, "New confidence": conf_cfg})

    # ---------- images
    st.markdown("#### Images")
    if test:
        cols = st.columns(4)
        cols[0].image(I["original"], caption="Input image (32×32)", width="stretch")
        cols[1].image(I["normal_cam_clean"], caption="Standard model looks here", width="stretch")
        cols[2].image(I["robust_cam_clean"], caption="Robust model looks here", width="stretch")
        st.caption("Grad-CAM heatmaps: red areas pushed each model hardest toward its answer.")
    else:
        which = st.segmented_control("Show images for", list(NAMES.values()), default=NAMES["normal"],
                                     key="img_model") or NAMES["normal"]
        k = "normal" if which == NAMES["normal"] else "robust"
        has_def = res["defense"] != "none"
        cols = st.columns(4 if has_def else 3)
        cols[0].image(I["original"], caption="Original", width="stretch")
        cols[1].image(I[f"{k}_raw"], caption="Adversarial image", width="stretch")
        cols[2].image(I[f"{k}_noise"], caption="Perturbation, amplified ×10", width="stretch")
        if has_def:
            cols[3].image(I[f"{k}_adv"], caption=f"After {res['defense_name'].lower()}", width="stretch")
        st.caption(f"Each model gets its own adversarial image, built from its own gradients. You are viewing the one "
                   f"made for the {which.lower()}. Largest pixel change: {res['models'][k]['linf']:.0f}/255. "
                   "Hover an image and use the expand icon for full screen.")
        s1, s2 = st.columns([1, 1.4], gap="large")
        with s1:
            ui.compare_slider(I["original"], I[f"{k}_adv"], CT, "Original", "Model input")
        with s2:
            st.markdown("**Where the model looks (Grad-CAM)**")
            c = st.columns(2)
            c[0].image(I[f"{k}_cam_clean"], caption="Before the attack", width="stretch")
            c[1].image(I[f"{k}_cam_adv"], caption="After the attack", width="stretch")
            st.caption("Red areas pushed the model hardest toward its answer. After a successful attack the focus "
                       "often moves to meaningless areas.")

    # ---------- charts
    st.markdown("#### " + ("Probability of each class" if test else "Probability of each class after the attack"))
    c = st.columns(2, gap="large")
    for col, chart in zip(c, charts.class_probs(res, CT, test, NAMES)):
        col.altair_chart(chart, width="stretch")
    st.caption("All 10 classes the models can choose from. A class that is not in this list cannot be predicted.")
    if not test:
        g1, g2 = st.columns([1, 1.5], gap="large")
        with g1:
            st.markdown("#### Confidence before vs after")
            st.altair_chart(charts.before_after(res, CT, NAMES), width="stretch")
            st.caption("Confidence in each model's first answer, before and after its attack.")
        with g2:
            st.markdown("#### Confidence vs attack strength")
            st.altair_chart(charts.strength_curve(sw, CT, res["eps"], NAMES), width="stretch")
            st.caption("For this image: how sure each model stays about its first answer as ε grows. Crosses mark "
                       "where the prediction changed and circles where it stayed the same."
                       + (" This curve uses 5 PGD steps to stay fast." if res["attack"] == "pgd" else ""))
        with st.expander("Strength curve data"):
            st.dataframe(pd.DataFrame({
                "ε (×1/255)": sw["eps"],
                "Standard: confidence %": [round(v * 100, 1) for v in sw["normal"]["conf"]],
                "Standard: changed": sw["normal"]["flipped"],
                "Robust: confidence %": [round(v * 100, 1) for v in sw["robust"]["conf"]],
                "Robust: changed": sw["robust"]["flipped"]}), hide_index=True, width="stretch")

    # ---------- export
    st.markdown("#### Export")
    e1, e2, e3 = st.columns(3)
    fname = re.sub(r"[^\w.\- ]", "", r["name"] or "image")[:60] or "image"
    with e1:
        if ss.get("pdf_key") == r["key"]:
            st.download_button("Download PDF report", ss.pdf_bytes, file_name="adversarial-report.pdf",
                               mime="application/pdf", type="primary", icon=":material/download:", width="stretch")
        elif st.button("Create PDF report", icon=":material/picture_as_pdf:", width="stretch"):
            with st.spinner("Building the report…"):
                ss.pdf_bytes = make_pdf(r["data"], r["attack"], r["eps"], r["defense"], fname)
                ss.pdf_key = r["key"]
            st.rerun()
    e2.download_button("Download results (JSON)", results_json(res, sw, test, true_label, r["name"]),
                       file_name="experiment.json", mime="application/json", icon=":material/data_object:", width="stretch")
    e3.download_button("Download table (CSV)", comparison_table(res, test, true_label).to_csv(index=False),
                       file_name="experiment.csv", mime="text/csv", icon=":material/table:", width="stretch")


def session_summary(hist):
    """Real counts from this session's attack runs: how often each model's prediction changed."""
    runs = [e for e in hist if e["Mode"] == "Attack" and e.get("_drop") is not None]
    if not runs:
        return
    n = len(runs)
    rows = []
    for key, col in (("normal", "Standard changed"), ("robust", "Robust changed")):
        rows += [{"Model": NAMES[key], "Measure": "Prediction changed",
                  "Percent": sum(e[col] == "yes" for e in runs) / n * 100},
                 {"Model": NAMES[key], "Measure": "Average confidence drop",
                  "Percent": max(sum(e["_drop"][key] for e in runs) / n * 100, 0)}]
    df = pd.DataFrame(rows)
    c1, c2 = st.columns([1, 1.4], gap="large", vertical_alignment="center")
    with c1:
        sc = df[df.Measure == "Prediction changed"].set_index("Model")["Percent"]
        st.markdown(
            '<div class="kpis" style="grid-template-columns:1fr 1fr">'
            f'<div class="kpi"><div class="v">{sc[NAMES["normal"]]:.0f}%</div><div class="l">Standard model fooled</div></div>'
            f'<div class="kpi"><div class="v">{sc[NAMES["robust"]]:.0f}%</div><div class="l">Robust model fooled</div></div>'
            '</div>', unsafe_allow_html=True)
        st.caption(f"Across your {n} attack run{'s' if n != 1 else ''} in this session. \"Fooled\" means the "
                   "prediction changed after the attack.")
    with c2:
        st.altair_chart(charts.session_bars(df, CT), width="stretch")


def show_history():
    if not ss.history:
        return
    st.markdown('<div class="hr" style="margin-top:1.2rem"></div>', unsafe_allow_html=True)
    st.markdown("### Experiment history")
    session_summary(ss.history)
    with st.expander(f"All experiments ({len(ss.history)} this session)", icon=":material/history:",
                     expanded=len(ss.history) <= 5):
        h = pd.DataFrame(ss.history).drop(columns=["_drop"], errors="ignore")
        st.dataframe(h, hide_index=True, width="stretch")
        if len(ss.history) >= 2:
            pick = st.multiselect("Compare two experiments", h["#"].tolist(), max_selections=2,
                                  default=h["#"].tolist()[-2:], format_func=lambda i: f"Experiment {i}")
            if len(pick) == 2:
                comp = h[h["#"].isin(pick)].set_index("#").T.astype(str)
                comp.columns = [f"Experiment {c}" for c in comp.columns]
                st.dataframe(comp, width="stretch")
        c1, c2 = st.columns([1, 3])
        c1.download_button("Download history (CSV)", h.to_csv(index=False), file_name="history.csv", mime="text/csv")
        if c2.button("Clear history"):
            ss.history = []
            st.rerun()


# ================================================================ MODEL RESULTS
def model_results():
    st.markdown('<div class="page-head"><h1>Model Results</h1>'
                '<p>How the two ResNet-18 models hold up on clean and attacked CIFAR-10 test images.</p></div>',
                unsafe_allow_html=True)
    st.write("")
    st.markdown('<span class="badge-fixed">Fixed benchmark</span> &nbsp;<span class="note">Measured once on 1,000 '
                'random CIFAR-10 test images (seed 0), white-box attacks at ε = 8/255, PGD with 10 steps. These '
                'numbers do not change with the playground settings.</span>', unsafe_allow_html=True)
    st.write("")
    st.markdown(
        '<div class="kpis">'
        '<div class="kpi"><div class="v">92.6% <small>→ 0.0%</small></div><div class="l">Standard model, clean → PGD</div></div>'
        '<div class="kpi"><div class="v">84.6% <small>→ 38.8%</small></div><div class="l">Robust model, clean → PGD</div></div>'
        '<div class="kpi"><div class="v">+38.8 <small>pts</small></div><div class="l">Robust advantage under PGD</div></div>'
        '<div class="kpi"><div class="v">8/255 <small>≈ 3.1%</small></div><div class="l">Largest change per pixel</div></div>'
        '</div>', unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown("**Accuracy on clean and attacked images**")
            st.altair_chart(charts.grouped_bars(BENCH, CT, "Test"), width="stretch")
            st.caption("The standard model is the most accurate on clean images but almost every FGSM or PGD image "
                       "fools it. The robust model gives up 8 points of clean accuracy and keeps far more under attack.")
    with c2:
        with st.container(border=True):
            st.markdown("**Robustness profile**")
            st.altair_chart(charts.profile_lines(BENCH, CT), width="stretch")
            st.caption("The same numbers as a line per model: the flatter the line, the more robust the model. "
                       "PGD is the stronger attack, so it is the lowest point for both.")
    c3, c4 = st.columns(2, gap="large")
    with c3:
        with st.container(border=True):
            st.markdown("**Does JPEG compression help against PGD?**")
            st.altair_chart(charts.grouped_bars(JPEG_BENCH, CT, "Test"), width="stretch")
            st.caption("Saving the attacked image as JPEG (quality 60) washes out part of the noise. It lifts the "
                       "standard model from 0% to 38.6%, and the robust model with JPEG does best at 46.4%.")
    with c4:
        with st.container(border=True):
            st.markdown("**The numbers**")
            t = pd.concat([BENCH, JPEG_BENCH[JPEG_BENCH["Test"].str.contains("JPEG")]])
            pv = t.pivot(index="Test", columns="Model", values="Accuracy").reindex(
                ["Clean", "FGSM ε=8", "PGD ε=8", "PGD ε=8 + JPEG"])[["Standard model", "Robust model"]]
            pv["Robust − Standard"] = pv["Robust model"] - pv["Standard model"]
            st.dataframe(pv.style.format("{:+.1f}", subset=["Robust − Standard"]).format("{:.1f}", subset=["Standard model", "Robust model"]), width="stretch")
            st.download_button("Download benchmark (CSV)", t.to_csv(index=False), file_name="benchmark.csv",
                               mime="text/csv", icon=":material/download:")
            st.caption("Accuracy in %. Standard model: normal training, 15 epochs. Robust model: adversarial training "
                       "on clean + FGSM images (ε = 8/255).")
    classification_metrics()


def classification_metrics():
    """Accuracy, precision, recall and F1 measured by tools/metrics.py on the same 1,000 test images."""
    M = load_metrics()
    st.write("")
    st.markdown("### Accuracy, Precision, Recall and F1-score")
    if not M:
        st.info("Run `python tools/metrics.py` in the website folder to measure these metrics.")
        return
    st.markdown(f'<span class="badge-fixed">Measured</span> &nbsp;<span class="note">{M["n_images"]:,} CIFAR-10 test '
                f'images (seed {M["seed"]}), the true labels, ε = {M["eps_255"]}/255. Precision, recall and F1 are '
                'averaged over the 10 classes (macro average).</span>', unsafe_allow_html=True)
    st.write("")
    names = {k: v for k, v in METRIC_TESTS.items() if k in M["models"]["normal"]}
    cond = st.segmented_control("Test images", list(names), default="clean", key="metric_cond",
                                format_func=lambda k: names[k]) or "clean"
    S = {k: M["models"][k][cond] for k in ("normal", "robust")}
    keys = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]

    tiles = "".join(
        f'<div class="kpi"><div class="v">{S["normal"][k]:.1f}% <small>vs {S["robust"][k]:.1f}%</small></div>'
        f'<div class="l">{label}: Standard vs Robust</div></div>' for k, label in keys)
    st.markdown(f'<div class="kpis">{tiles}</div>', unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.markdown(f"**All four metrics: {names[cond]}**")
            df = pd.DataFrame([{"Model": NAMES[m], "Metric": label, "Score": S[m][k]}
                               for m in ("normal", "robust") for k, label in keys])
            st.altair_chart(charts.metric_bars(df, CT), width="stretch")
            st.caption("Accuracy is the share of images labelled correctly. Precision: when a model names a class, "
                       "how often it is right. Recall: how many images of each class it finds. F1 combines the two.")
    with c2:
        with st.container(border=True):
            st.markdown(f"**F1-score per class: {names[cond]}**")
            pc = pd.DataFrame([{"Model": NAMES[m], "Class": c, "F1-score": v["f1"]}
                               for m in ("normal", "robust") for c, v in S[m]["per_class"].items()])
            st.altair_chart(charts.per_class_bars(pc, CT), width="stretch")
            st.caption("Some classes are easier than others. Hover a bar for the exact value.")

    with st.container(border=True):
        st.markdown("**All tests side by side**")
        rows = []
        for t_key, t_name in names.items():
            for k, label in keys:
                a, b = M["models"]["normal"][t_key][k], M["models"]["robust"][t_key][k]
                rows.append({"Test": t_name, "Metric": label, "Standard model": a, "Robust model": b,
                             "Robust − Standard": round(b - a, 1)})
        tab = pd.DataFrame(rows)
        st.dataframe(tab.style.format("{:.1f}", subset=["Standard model", "Robust model"])
                     .format("{:+.1f}", subset=["Robust − Standard"]), hide_index=True, width="stretch")
        st.download_button("Download metrics (CSV)", tab.to_csv(index=False), file_name="metrics.csv",
                           mime="text/csv", icon=":material/download:")
        st.caption("In %. PGD starts from random noise, so its accuracy here can differ by a few tenths of a point "
                   "from the fixed benchmark above.")

    with st.expander("Confusion matrices and per-class numbers"):
        cc = st.columns(2, gap="large")
        for col, m in zip(cc, ("normal", "robust")):
            col.altair_chart(charts.confusion(S[m]["confusion"], M["classes"], CT["standard" if m == "normal" else "robust"],
                                              CT, f"{NAMES[m]}: {names[cond]}"), width="stretch")
        st.caption("Rows are the true class and columns the predicted class. The diagonal holds the correct answers.")
        per = pd.DataFrame([{"Class": c, "Model": NAMES[m], "Precision": v["precision"], "Recall": v["recall"],
                             "F1-score": v["f1"], "Images": v["support"]}
                            for m in ("normal", "robust") for c, v in S[m]["per_class"].items()])
        pct_col = st.column_config.NumberColumn(format="%.1f")
        st.dataframe(per, hide_index=True, width="stretch",
                     column_config={"Precision": pct_col, "Recall": pct_col, "F1-score": pct_col})


# ================================================================ LEARN
def learn():
    st.markdown('<div class="page-head"><h1>Learn</h1>'
                '<p>Adversarial machine learning in plain English, with the maths for those who want it.</p></div>',
                unsafe_allow_html=True)
    st.write("")
    st.markdown("#### What is an adversarial attack?")
    st.markdown("An image classifier looks at a picture and names what is in it. An **adversarial attack** changes the "
                "picture by an amount too small for people to notice, chosen so that the model gives a wrong answer. "
                "It is like an optical illusion made for one specific model.")
    st.markdown(ui.pipeline_diagram(T), unsafe_allow_html=True)

    st.markdown("#### Random noise vs adversarial noise")
    samples = load_samples()
    if samples:
        c1, c2 = st.columns([1, 2.2], gap="large")
        with c1:
            pick = st.selectbox("Sample image", [s["label"] for s in samples], key="learn_sample")
            s = next(x for x in samples if x["label"] == pick)
            st.image(Image.open(io.BytesIO(s["bytes"])).convert("RGB").resize((160, 160), Image.NEAREST))
            go = st.button("Compare noise types", icon=":material/compare:")
        with c2:
            if go or ss.get("learn_done") == pick:
                with st.spinner("Running the standard model…"):
                    df, first = noise_vs_fgsm(s["bytes"])
                ss.learn_done = pick
                st.altair_chart(charts.noise_compare(df, CT), width="stretch")
                st.caption(f"The standard model's confidence in its first answer ({first}) as ε grows. Random noise of "
                           "the same size barely matters; FGSM noise, aimed using the gradient, breaks it quickly. "
                           "Computed live.")
            else:
                st.info("Press **Compare noise types** to run both kinds of noise on the selected sample.")
    else:
        st.markdown("Random noise of the same size barely changes a prediction. Adversarial noise is aimed using the "
                    "model's gradient, so it breaks the model quickly. Try both in the Playground.")

    st.markdown("#### FGSM: one big step")
    st.markdown("The **Fast Gradient Sign Method** asks the model which way each pixel should move to make it more "
                "wrong, then moves every pixel by exactly ε in that direction.")
    st.latex(r"x_{adv} = \operatorname{clip}_{[0,1]}\big(x + \varepsilon \cdot \operatorname{sign}(\nabla_x \mathcal{L}(f(x), y))\big)")
    with st.expander("Technical details"):
        st.markdown("- $x$ is the image, $y$ the model's own prediction, $\\mathcal{L}$ the cross-entropy loss.\n"
                    "- Taking only the **sign** of the gradient makes every pixel move by the full ε, which uses the "
                    "whole budget of an $L_\\infty$ attack.\n"
                    "- One forward and one backward pass: very fast, but not the strongest attack.")

    st.markdown("#### PGD: many small steps")
    st.markdown("**Projected Gradient Descent** repeats a small FGSM step 10 times, checking the gradient again each "
                "time, and pulls the image back so no pixel moves more than ε. It is the standard test for robustness.")
    st.latex(r"x^{t+1} = \Pi_{\|x' - x\|_\infty \le \varepsilon}\Big(x^{t} + \alpha \cdot \operatorname{sign}(\nabla_x \mathcal{L}(f(x^{t}), y))\Big)")
    with st.expander("Technical details"):
        st.markdown("- This app uses 10 steps with step size $\\alpha = 2/255$ and a random start inside the ε-ball.\n"
                    "- $\\Pi$ is the projection: clip each pixel back to $[x - \\varepsilon, x + \\varepsilon]$ and to $[0, 1]$.")

    st.markdown("#### Adversarial training")
    st.markdown("Train the model on attacked images labelled with the right answer, so it learns to ignore the noise. "
                "The robust model was trained on clean plus FGSM images (ε = 8/255).")
    st.latex(r"\min_\theta \; \mathbb{E}_{(x,y)} \Big[ \max_{\|\delta\|_\infty \le \varepsilon} \mathcal{L}\big(f_\theta(x + \delta), y\big) \Big]")
    st.caption("The inner max is the attacker; the outer min is training. The trade-off: clean accuracy fell from "
               "92.6% to 84.6%, but PGD accuracy rose from 0% to 38.8% (see Model Results).")

    st.markdown("#### Defenses at a glance")
    d1, d2, d3 = st.columns(3)
    d1.markdown('<div class="mcard"><h4>Adversarial training</h4><div class="note">Changes the model itself. The most '
                'reliable defense here, at the cost of some clean accuracy.</div></div>', unsafe_allow_html=True)
    d2.markdown('<div class="mcard"><h4>JPEG compression</h4><div class="note">Cleans the input. Cheap and helps a lot '
                'against these attacks, but an attacker who knows about it can adapt.</div></div>', unsafe_allow_html=True)
    d3.markdown('<div class="mcard"><h4>Light blur</h4><div class="note">Smooths the input. Removes some fine noise '
                'but also some real detail.</div></div>', unsafe_allow_html=True)

    st.markdown("#### The model: ResNet-18")
    st.markdown(ui.resnet_diagram(T), unsafe_allow_html=True)
    with st.expander("Technical details"):
        st.markdown("- About 11 million parameters, 4 stages of residual blocks (each with a skip connection).\n"
                    "- Adapted for small 32×32 images: the first layer is a 3×3 convolution with stride 1 and the "
                    "max-pool is removed.\n- Inputs are in $[0, 1]$ with no normalisation; output is 10 class scores.")

    st.markdown("#### The data: CIFAR-10")
    st.markdown("60,000 colour images of 32×32 pixels in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, "
                "horse, ship and truck. 50,000 are used for training and 10,000 for testing.")
    if samples:
        cols = st.columns(len(samples))
        for col, s in zip(cols, samples):
            col.image(Image.open(io.BytesIO(s["bytes"])).convert("RGB").resize((96, 96), Image.NEAREST),
                      caption=s["label"], width="stretch")
        st.caption("Real CIFAR-10 test images, shown enlarged. At 32×32, small changes can matter a lot.")

    st.markdown("#### Glossary")
    st.markdown("- **ε (epsilon):** the most any single pixel may change. 8/255 is about 3% of the brightness range.\n"
                "- **White-box attack:** the attacker knows the model and its gradients. All attacks here are white-box.\n"
                "- **Confidence:** the probability the model gives its answer, from 0% to 100%.\n"
                "- **Robustness:** how well a model keeps the right answer under attack.\n"
                "- **Grad-CAM:** a heatmap of which parts of the image most influenced the prediction.")


if page == "Playground":
    playground()
elif page == "Model Results":
    model_results()
else:
    learn()
