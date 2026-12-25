"""Adversarial ML Lab, Streamlit version.

Same features as the FastAPI website, reusing its code (app/ml.py and app/report.py),
so it can run for free on Streamlit Community Cloud.
Deploy with main file path: website/streamlit_app.py
"""
import hashlib
import os
import re
import sys

import altair as alt
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import ml  # noqa: E402
from app.report import build_pdf  # noqa: E402

# The free Streamlit server has a small CPU share. Using more threads than that
# makes PyTorch slower and gets the app throttled, so keep it at 2.
torch.set_num_threads(2)

st.set_page_config(page_title="Adversarial ML Lab", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={})

NORMAL_C, ROBUST_C = "#e11d48", "#2563eb"
NAMES = {"normal": "Normal model", "robust": "Robust model"}
MODEL_DOMAIN = list(NAMES.values())
MODEL_SCALE = alt.Scale(domain=MODEL_DOMAIN, range=[NORMAL_C, ROBUST_C])
ATTACK_LABELS = {"FGSM": "fgsm", "PGD": "pgd", "Random noise": "noise"}
DEFENSE_LABELS = {"None": "none", "JPEG compression": "jpeg", "Light blur": "blur"}
SWEEP_EPS = [0, 2, 4, 6, 8, 10, 12, 14, 16]

# Accuracy measured on 1,000 random CIFAR-10 test images (seed 0), ε in 1/255.
BENCH = pd.DataFrame([
    ("Normal model", "Clean images", 92.6), ("Robust model", "Clean images", 84.6),
    ("Normal model", "FGSM ε=8", 5.3), ("Robust model", "FGSM ε=8", 49.6),
    ("Normal model", "PGD ε=8", 0.0), ("Robust model", "PGD ε=8", 38.8),
], columns=["Model", "Test", "Accuracy"])
JPEG_BENCH = pd.DataFrame([
    ("Normal model", "No defense", 0.0), ("Robust model", "No defense", 38.8),
    ("Normal model", "JPEG compression", 38.6), ("Robust model", "JPEG compression", 46.4),
], columns=["Model", "Defense", "Accuracy"])

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, select, textarea { font-family: 'Inter', sans-serif; }
/* hide Streamlit's top toolbar (GitHub / Fork / menu) and footer */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
.stAppDeployButton, #MainMenu, footer, .hero [data-testid="stHeaderActionElements"] { display: none !important; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
.hero { background: linear-gradient(135deg, #4f46e5 0%, #2563eb 60%, #0ea5e9 100%); border-radius: 20px;
        padding: 34px 36px; color: #fff; margin-bottom: 18px; }
.hero .eyebrow { font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; opacity: .85; }
.hero h1 { color: #fff; font-size: 2.3rem; font-weight: 700; margin: .3rem 0 .5rem; line-height: 1.15; padding: 0; }
.hero p { color: rgba(255,255,255,.9); font-size: 1.05rem; max-width: 720px; margin: 0; }
.kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 22px; }
.kpi { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); border-radius: 14px; padding: 12px 16px; }
.kpi b { display: block; font-size: 1.6rem; font-weight: 700; }
.kpi span { font-size: 13px; opacity: .9; }
.card { border: 1px solid #e2e8f0; border-radius: 16px; padding: 18px 20px; background: #fff;
        box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.summary { background: #eef2ff; border: 1px solid #c7d2fe; border-radius: 14px; padding: 14px 18px;
           color: #1e1b4b; font-size: 1.02rem; margin-bottom: 6px; }
.verdict { border-radius: 16px; padding: 16px 18px; border: 1px solid #e2e8f0; background: #fff; height: 100%; }
.verdict .top { display: flex; justify-content: space-between; align-items: center; }
.verdict h4 { margin: 0; font-size: 1rem; color: #0f172a; padding: 0; }
.verdict .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
.badge { font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 99px; }
.badge.ok { background: #dcfce7; color: #166534; } .badge.bad { background: #ffe4e6; color: #9f1239; }
.badge.info { background: #e0e7ff; color: #3730a3; }
.flow { margin-top: 12px; font-size: 15px; color: #0f172a; }
.pill { display: inline-block; background: #f1f5f9; border-radius: 99px; padding: 4px 12px; font-weight: 600; }
.arrow { color: #94a3b8; margin: 0 8px; }
.muted { color: #64748b; font-size: 13px; }
.good { color: #15803d; font-weight: 600; } .bad { color: #be123c; font-weight: 600; }
.step { border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px; height: 100%; background: #fff; }
.step .n { display: inline-flex; width: 26px; height: 26px; border-radius: 50%; background: #eef2ff; color: #4f46e5;
           font-weight: 700; align-items: center; justify-content: center; margin-bottom: 8px; }
.step h4 { margin: 0 0 4px; font-size: 1rem; padding: 0; } .step p { margin: 0; color: #64748b; font-size: 14px; }
div[data-testid="stTabs"] button p { font-size: 15px; font-weight: 600; }
@media (max-width: 760px) { .kpis { grid-template-columns: 1fr; } .hero h1 { font-size: 1.7rem; } }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- compute
@st.cache_resource(show_spinner="Loading the models (only the first time)…")
def load_models():
    return ml.get_models()


def batched_sweep(m, x, y, attack, defense):
    """Confidence in the original answer for every ε at once (one batch instead of 9 runs).
    PGD uses 5 steps here to keep the chart fast on the free server."""
    n = len(SWEEP_EPS)
    X = x.repeat(n, 1, 1, 1)
    Y = y.repeat(n)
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


@st.cache_data(show_spinner=False, max_entries=24)
def run_analysis(data: bytes, attack: str, eps: int, defense: str, with_sweep: bool):
    models = load_models()
    x = ml.load_image(data)
    res = ml.analyze(x, attack, eps, defense)
    sw = None
    if with_sweep:
        sw = {"eps": SWEEP_EPS}
        for name, m in models.items():
            with torch.no_grad():
                y = ml.probs(m, x).argmax().view(1)
            sw[name] = batched_sweep(m, x, y, attack, defense)
    return res, sw


@st.cache_data(show_spinner=False, max_entries=8)
def make_pdf(data: bytes, attack: str, eps: int, defense: str, filename: str):
    res, sw = run_analysis(data, attack, eps, defense, True)
    return build_pdf(res, sw, filename)


# ---------------------------------------------------------------- helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def pct(v):
    return f"{v * 100:.1f}%"


def verdict_card(key, m, test):
    color = NORMAL_C if key == "normal" else ROBUST_C
    if test:
        badge = '<span class="badge info">Prediction</span>'
        flow = f'<span class="pill">{esc(m["clean_label"])} · {pct(m["clean_conf"])}</span>'
    else:
        badge = ('<span class="badge bad">Fooled</span>' if m["flipped"] else '<span class="badge ok">Held</span>')
        flow = (f'<span class="pill">{esc(m["clean_label"])} · {pct(m["clean_conf"])}</span><span class="arrow">→</span>'
                f'<span class="pill">{esc(m["attacked_label"])} · {pct(m["attacked_conf"])}</span>')
    drop = "" if test else f'<div class="muted" style="margin-top:10px">Confidence in its first answer dropped by <b>{pct(max(m["conf_drop"], 0))}</b></div>'
    return (f'<div class="verdict"><div class="top"><h4><span class="dot" style="background:{color}"></span>{NAMES[key]}</h4>'
            f'{badge}</div><div class="flow">{flow}</div>{drop}</div>')


def summary_text(res, test):
    n, b = res["models"]["normal"], res["models"]["robust"]
    if test:
        if n["clean_label"] == b["clean_label"]:
            return (f"Both models say <b>{esc(n['clean_label'])}</b>. If this picture was attacked, the attack did not "
                    f"change the answer, or it fooled both models the same way.")
        return (f"The models disagree: normal says <b>{esc(n['clean_label'])}</b>, robust says "
                f"<b>{esc(b['clean_label'])}</b>. If this picture was attacked, the normal model was probably fooled "
                f"and the robust model resisted.")
    if res["eps"] == 0:
        return (f"No attack applied (ε = 0). Normal says <b>{esc(n['clean_label'])}</b>, "
                f"robust says <b>{esc(b['clean_label'])}</b>.")
    v = lambda m: '<span class="bad">fooled</span>' if m["flipped"] else '<span class="good">held its answer</span>'  # noqa: E731
    d = f" and {res['defense_name'].lower()} as a defense" if res["defense"] != "none" else ""
    return (f"With <b>{res['attack_name']}</b> at ε = {res['eps']}/255{d}, the normal model was {v(n)} "
            f"and the robust model {v(b)}.")


def style(chart, height):
    if height is not None:
        chart = chart.properties(height=height)
    return (chart
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#475569", titleColor="#475569", gridColor="#eef2f7", domainColor="#cbd5e1",
                            labelFont="Inter", titleFont="Inter", labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor="#334155", labelFont="Inter", labelFontSize=12, orient="bottom", title=None,
                              columnPadding=20, symbolSize=90)
            .configure_text(font="Inter"))


def grouped_bars(df, x, group, value, height=260, fmt=".1f", suffix="%", domain=(0, 100)):
    """Grouped bars: one colour per model, value labels on top, hover tooltip."""
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", title=None, sort=list(dict.fromkeys(df[x])), axis=alt.Axis(labelAngle=0, labelLimit=200)),
        xOffset=alt.XOffset(f"{group}:N", sort=MODEL_DOMAIN),
        y=alt.Y(f"{value}:Q", title=f"{value} ({suffix})" if suffix else value,
                scale=alt.Scale(domain=list(domain))),
        color=alt.Color(f"{group}:N", scale=MODEL_SCALE),
        tooltip=[alt.Tooltip(f"{group}:N"), alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{value}:Q", format=fmt)])
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.8})
    labels = base.mark_text(dy=-7, fontSize=11).encode(text=alt.Text(f"{value}:Q", format=fmt),
                                                       color=alt.value("#334155"))
    return style(bars + labels, height)


def top5_chart(res, test):
    """Top-5 class probabilities, one small horizontal bar chart per model."""
    charts = []
    for k in ("normal", "robust"):
        preds = res["models"][k]["clean" if test else "attacked"]
        df = pd.DataFrame([{"Model": NAMES[k], "Class": p["label"], "Probability": p["prob"] * 100} for p in preds])
        base = alt.Chart(df).encode(
            y=alt.Y("Class:N", sort="-x", title=None),
            x=alt.X("Probability:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 110]),
                    axis=alt.Axis(values=[0, 25, 50, 75, 100])),
            tooltip=["Model", "Class", alt.Tooltip("Probability:Q", format=".1f")])
        bars = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=16,
                             color=NORMAL_C if k == "normal" else ROBUST_C)
        text = base.mark_text(align="left", dx=4, fontSize=11, color="#334155").encode(
            text=alt.Text("Probability:Q", format=".1f"))
        charts.append((bars + text).properties(
            title=alt.Title(NAMES[k], anchor="start", fontSize=13, font="Inter", color="#0f172a"),
            height=170, width=280))
    return style(alt.hconcat(*charts, spacing=40), None)


def strength_chart(sw, eps_now):
    rows = []
    for k in ("normal", "robust"):
        for e, c, f in zip(sw["eps"], sw[k]["conf"], sw[k]["flipped"]):
            rows.append({"Strength ε": e, "Confidence": c * 100, "Model": NAMES[k],
                         "Answer": "flipped" if f else "kept"})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Strength ε:Q", title="Attack strength ε (×1/255)", scale=alt.Scale(domain=[0, 16]),
                axis=alt.Axis(values=SWEEP_EPS)),
        y=alt.Y("Confidence:Q", title="Confidence in first answer (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", scale=MODEL_SCALE))
    line = base.mark_line(strokeWidth=2.5)
    pts = base.mark_point(size=80, filled=True, opacity=1).encode(
        shape=alt.Shape("Answer:N", scale=alt.Scale(domain=["kept", "flipped"], range=["circle", "cross"]),
                        legend=alt.Legend(title=None, orient="bottom", symbolFillColor="#64748b",
                                          symbolStrokeColor="#64748b", labelExpr="datum.label == 'kept' ? 'answer kept' : 'answer flipped'")),
        tooltip=["Model", "Strength ε", alt.Tooltip("Confidence:Q", format=".1f"), "Answer"])
    rule = alt.Chart(pd.DataFrame({"x": [eps_now]})).mark_rule(color="#4f46e5", strokeDash=[4, 4], opacity=.6).encode(x="x:Q")
    return style(line + pts + rule, 300)


# ---------------------------------------------------------------- page
st.markdown("""
<div class="hero">
  <span class="eyebrow">Adversarial ML Lab · interactive demo</span>
  <h1>Can a few invisible pixels fool an AI?</h1>
  <p>Upload a picture, attack it, and see how a normal image classifier breaks while one hardened by
  adversarial training holds on. Both are ResNet-18 models trained on CIFAR-10.</p>
  <div class="kpis">
    <div class="kpi"><b>92.6% → 0%</b><span>Normal model accuracy under a PGD attack (ε = 8/255)</span></div>
    <div class="kpi"><b>38.8%</b><span>Robust model accuracy under the same attack</span></div>
    <div class="kpi"><b>~3%</b><span>The most any pixel changes at ε = 8/255, invisible to people</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

play, results, learn = st.tabs(["🧪  Playground", "📊  Model results", "📘  Learn"])

with play:
    left, right = st.columns([1, 2.3], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### 1 · Your picture")
            up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
            st.caption("Best with a plane, car, bird, cat, deer, dog, frog, horse, ship or truck.")

            st.markdown("#### 2 · What to do")
            mode = st.segmented_control("Mode", ["Attack my image", "Test as-is"], default="Attack my image",
                                        label_visibility="collapsed") or "Attack my image"
            test = mode == "Test as-is"
            if test:
                st.info("Nothing is added to your picture. Both models just classify it, so you can check an image "
                        "that was already attacked somewhere else.")
                attack, eps, defense = "fgsm", 0, "none"
            else:
                attack = ATTACK_LABELS[st.segmented_control(
                    "Attack", list(ATTACK_LABELS), default="FGSM",
                    help="FGSM: one big step. PGD: 10 small steps, stronger. Random: same-size noise, for comparison.")
                    or "FGSM"]
                eps = st.slider("Strength ε (×1/255)", 0, 16, 8,
                                help="The most any pixel may change. 8/255 is about 3% of the brightness range.")
                defense = DEFENSE_LABELS[st.selectbox("Defense on the input", list(DEFENSE_LABELS))]

            with_sweep = not test
            go = st.button("Analyze image" if test else "Run attack", type="primary", width="stretch",
                           disabled=up is None)
            st.caption("Images are shrunk to 32×32, the size the models were trained on. "
                       "Each attack is built against the model it is tested on (white-box).")

    with right:
        if up is None:
            st.markdown("### How it works")
            c1, c2, c3 = st.columns(3)
            for col, n, h, p in [(c1, 1, "Add a picture", "Upload a photo of a plane, car, bird, cat, deer, dog, frog, horse, ship or truck."),
                                 (c2, 2, "Attack it", "Pick FGSM or PGD and a strength. The changes are tiny, often invisible to you."),
                                 (c3, 3, "Compare", "See which model gets fooled, where it looks, and download a PDF report.")]:
                col.markdown(f'<div class="step"><span class="n">{n}</span><h4>{h}</h4><p>{p}</p></div>',
                             unsafe_allow_html=True)
            st.markdown("")
            st.markdown("##### Accuracy of both models under attack")
            st.altair_chart(grouped_bars(BENCH, "Test", "Model", "Accuracy"), width="stretch")
            st.caption("Measured on 1,000 random CIFAR-10 test images. See the Model results tab for more.")
        else:
            data = up.getvalue()
            if len(data) > 8 * 1024 * 1024:
                st.error("Image is larger than 8 MB.")
                st.stop()
            key = (hashlib.sha1(data).hexdigest(), attack, eps, defense, with_sweep)
            if go:
                try:
                    with st.spinner("Running the models…"):
                        st.session_state["res"] = (key, *run_analysis(data, attack, eps, defense, with_sweep))
                except Exception:
                    st.session_state.pop("res", None)
                    st.error("Could not read that file as an image.")
                    st.stop()
            saved = st.session_state.get("res")
            if not saved or saved[0][0] != key[0]:
                st.image(data, caption="Your picture", width=220)
                st.info("Choose your settings, then click **" + ("Analyze image" if test else "Run attack") + "**.")
                st.stop()
            if saved[0] != key:
                st.warning("You changed the settings. Click **" + ("Analyze image" if test else "Run attack")
                           + "** to update the results.")
            (_, s_attack, s_eps, s_defense, _), res, sw = saved
            s_test = not saved[0][4]
            I = res["images"]

            st.markdown(f'<div class="summary">{summary_text(res, s_test)}</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            a.markdown(verdict_card("normal", res["models"]["normal"], s_test), unsafe_allow_html=True)
            b.markdown(verdict_card("robust", res["models"]["robust"], s_test), unsafe_allow_html=True)

            st.markdown("#### What the models see")
            if s_test:
                c = st.columns(4)
                c[0].image(I["original"], caption="Your image (32×32)", width="stretch")
                c[1].image(I["normal_cam_clean"], caption="Normal model looks here", width="stretch")
                c[2].image(I["robust_cam_clean"], caption="Robust model looks here", width="stretch")
                st.caption("Heatmaps (Grad-CAM): red areas pushed each model hardest toward its answer.")
            else:
                cols = st.columns(4)
                for col, (k, cap) in zip(cols, [("original", "Original"), ("normal_noise", "Noise added (×10)"),
                                                ("normal_adv", "Attacked · normal"), ("robust_adv", "Attacked · robust")]):
                    col.image(I[k], caption=cap, width="stretch")
                st.caption("The noise is amplified ×10 so you can see it. In the real attacked image it is almost invisible.")

            st.markdown("#### " + ("Top 5 predictions" if s_test else "Top 5 predictions after the attack"))
            st.altair_chart(top5_chart(res, s_test), width="stretch")

            if not s_test:
                g1, g2 = st.columns(2, gap="large")
                with g1:
                    st.markdown("#### Confidence before vs after")
                    rows = []
                    for k in ("normal", "robust"):
                        m = res["models"][k]
                        rows += [{"Model": NAMES[k], "Stage": "Before attack", "Confidence": m["clean_conf"] * 100},
                                 {"Model": NAMES[k], "Stage": "After attack",
                                  "Confidence": (m["clean_conf"] - m["conf_drop"]) * 100}]
                    st.altair_chart(grouped_bars(pd.DataFrame(rows), "Stage", "Model", "Confidence", height=280),
                                    width="stretch")
                    st.caption("How sure each model is about its first answer.")
                with g2:
                    st.markdown("#### Where the models look")
                    t1, t2 = st.tabs(["Normal model", "Robust model"])
                    for tab, k in ((t1, "normal"), (t2, "robust")):
                        with tab:
                            c = st.columns(2)
                            c[0].image(I[f"{k}_cam_clean"], caption="Before attack", width="stretch")
                            c[1].image(I[f"{k}_cam_adv"], caption="After attack", width="stretch")
                    st.caption("Grad-CAM heatmaps. Red areas pushed the model hardest toward its answer.")

                st.markdown("#### Confidence vs attack strength")
                st.altair_chart(strength_chart(sw, s_eps), width="stretch")
                st.caption("How sure each model stays about its first answer as the attack gets stronger. "
                           "Crosses mark where the answer flipped. The dashed line is your setting."
                           + (" PGD uses 5 steps in this chart to keep it fast." if s_attack == "pgd" else ""))

                with st.expander("See the numbers"):
                    st.dataframe(pd.DataFrame({
                        "ε": sw["eps"],
                        "Normal: confidence %": [round(c * 100, 1) for c in sw["normal"]["conf"]],
                        "Normal: flipped": sw["normal"]["flipped"],
                        "Robust: confidence %": [round(c * 100, 1) for c in sw["robust"]["conf"]],
                        "Robust: flipped": sw["robust"]["flipped"]}), hide_index=True, width="stretch")

            st.markdown("#### Report")
            name = re.sub(r"[^\w.\- ]", "", up.name or "image")[:60] or "image"
            if st.button("Create PDF report"):
                with st.spinner("Building the report…"):
                    st.session_state["pdf"] = (saved[0], make_pdf(data, s_attack, s_eps, s_defense, name))
            pdf = st.session_state.get("pdf")
            if pdf and pdf[0] == saved[0]:
                st.download_button("Download PDF report", pdf[1], file_name="adversarial-report.pdf",
                                   mime="application/pdf", type="primary")

with results:
    st.markdown("### How the two models compare")
    st.caption("Measured on 1,000 random CIFAR-10 test images. Accuracy = share of images the model gets right.")
    r1, r2 = st.columns(2, gap="large")
    with r1:
        st.markdown("##### Accuracy on clean and attacked images")
        st.altair_chart(grouped_bars(BENCH, "Test", "Model", "Accuracy"), width="stretch")
        st.caption("The normal model is the most accurate on clean pictures but collapses under attack. "
                   "The robust model gives up a little clean accuracy and keeps far more under attack.")
    with r2:
        st.markdown("##### Does JPEG compression help? (PGD, ε = 8)")
        st.altair_chart(grouped_bars(JPEG_BENCH, "Defense", "Model", "Accuracy"), width="stretch")
        st.caption("Compressing the attacked picture as JPEG washes out part of the noise. It helps both models, "
                   "and the robust model with JPEG does best.")
    with st.expander("See the numbers"):
        t = BENCH.pivot(index="Test", columns="Model", values="Accuracy").loc[["Clean images", "FGSM ε=8", "PGD ε=8"]]
        st.dataframe(t.style.format("{:.1f}%"), width="stretch")
    st.markdown("##### The trade-off in one line")
    st.markdown("Robustness costs about **8 points** of clean accuracy (92.6% → 84.6%) but buys **+38.8 points** "
                "under a PGD attack (0% → 38.8%).")

with learn:
    st.markdown("""
### Adversarial attacks, explained simply
Why tiny changes that people can't see can completely fool an image classifier, and how we can defend against it.

#### What is an adversarial attack?
An image classifier looks at a picture and says what is in it, for example "cat, 92% sure". An **adversarial attack** changes the picture by a tiny amount, so small that a person sees the same cat, but the model now says "dog" or "truck" with high confidence.

Think of it like an optical illusion designed for one specific AI. It doesn't fool people, but it reliably fools that model.

#### Why does it work?
A neural network decides based on thousands of small patterns in the pixels. If you know which direction to nudge each pixel to make the wrong answer more likely, you can add up thousands of tiny nudges into one big effect. The model's **gradient** tells us exactly that direction, so an attacker who has the model can compute the "worst possible" noise.

That is also why **random** noise of the same size does almost nothing. Try the "Random noise" option in the playground: the noise is just as strong, but it doesn't point in a harmful direction.

#### FGSM: one big step
The **Fast Gradient Sign Method** asks the model: "for each pixel, which way should it move to make you more wrong?" Then it moves every pixel by exactly ε in that direction, all at once.
""")
    st.latex(r"x_{adv} = x + \varepsilon \cdot \operatorname{sign}(\nabla_x \text{loss})")
    st.markdown("""
*x* is the image, ε is the attack strength, and ∇ₓ loss is the gradient: how the error changes when each pixel changes.

#### PGD: many small steps
**Projected Gradient Descent** is FGSM repeated. It takes 10 small steps, checks the gradient again after each one, and keeps the total change within ε. Because it can correct its course, PGD is stronger than FGSM and is the standard way to test whether a model is truly robust.

#### How do we defend?
- **Adversarial training:** show the model attacked images during training, labelled with the right answer, so it learns to ignore the noise. This is what our robust model uses.
- **Input cleaning:** JPEG compression or a light blur can wash out some noise before the model sees it. Cheap, but a smart attacker can work around it.
- **The trade-off:** robust models are usually a bit less accurate on normal, clean images. Safety costs some accuracy.

#### What this project does
- **Normal model:** a ResNet-18 trained on CIFAR-10 (60,000 small 32×32 pictures in 10 classes) for 15 epochs.
- **Attack:** FGSM and PGD with strength up to ε = 8/255, which drop the normal model's accuracy sharply.
- **Defense:** a second ResNet-18 trained on clean plus FGSM-attacked images (adversarial training).
- **Compare:** both models on clean, FGSM and PGD images. The playground lets you repeat this on your own pictures.

#### Glossary
- **ε (epsilon):** the most any single pixel may change. 8/255 means about 3% of the full brightness range.
- **White-box attack:** the attacker knows the model and its gradients. All attacks here are white-box.
- **Confidence:** the probability the model gives its answer, from 0% to 100%.
- **Robustness:** how well a model keeps the right answer under attack.
- **Grad-CAM:** a heatmap of which image regions most influenced the prediction.
""")
