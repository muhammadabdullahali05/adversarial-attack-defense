"""Adversarial ML Lab, Streamlit version.

Same features as the FastAPI website, reusing its code (app/ml.py and app/report.py),
so it can run for free on Streamlit Community Cloud.
Deploy with main file path: website/streamlit_app.py
"""
import os
import re
import sys

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import ml  # noqa: E402
from app.report import build_pdf  # noqa: E402

st.set_page_config(page_title="Adversarial ML Lab", page_icon="🛡️", layout="wide")

NORMAL_C, ROBUST_C = "#e11d48", "#2563eb"
NAMES = {"normal": "Normal model", "robust": "Robust model"}
ATTACK_LABELS = {"FGSM": "fgsm", "PGD": "pgd", "Random noise": "noise"}
DEFENSE_LABELS = {"None": "none", "JPEG compression": "jpeg", "Light blur": "blur"}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.eyebrow { color:#4f46e5; font-weight:600; font-size:13px; letter-spacing:.06em; text-transform:uppercase; }
.hero h1 { font-size:2.3rem; font-weight:700; color:#0f172a; margin:.2rem 0 .4rem; }
.hero p { color:#64748b; font-size:1.05rem; max-width:720px; }
.summary { background:#eef2ff; border:1px solid #c7d2fe; border-radius:12px; padding:14px 18px; color:#1e1b4b; font-size:1.02rem; }
.mcard { border:1px solid #e2e8f0; border-radius:14px; padding:16px 18px; background:#fff; }
.mhead { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
.mhead h3 { margin:0; font-size:1.05rem; color:#0f172a; }
.badge { font-size:12px; font-weight:600; padding:3px 10px; border-radius:99px; }
.badge.ok { background:#dcfce7; color:#166534; } .badge.bad { background:#ffe4e6; color:#9f1239; }
.pill { display:inline-block; background:#f1f5f9; border-radius:99px; padding:4px 12px; font-weight:600; color:#0f172a; font-size:14px; }
.arrow { color:#94a3b8; margin:0 8px; }
.bar { display:grid; grid-template-columns:90px 1fr 52px; gap:8px; align-items:center; font-size:13px; color:#334155; margin:5px 0; }
.track { height:8px; background:#f1f5f9; border-radius:99px; overflow:hidden; }
.fill { height:100%; border-radius:99px; }
.v { text-align:right; color:#64748b; }
.muted { color:#64748b; font-size:13px; }
.good { color:#16a34a; font-weight:600; } .bad { color:#e11d48; font-weight:600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the models…")
def load_models():
    return ml.get_models()


@st.cache_data(show_spinner=False, max_entries=20)
def run_analysis(data: bytes, attack: str, eps: int, defense: str):
    load_models()
    x = ml.load_image(data)
    res = ml.analyze(x, attack, eps, defense)
    sw = ml.sweep(x, attack, defense)
    return res, sw


@st.cache_data(show_spinner=False, max_entries=10)
def make_pdf(data: bytes, attack: str, eps: int, defense: str, filename: str):
    res, sw = run_analysis(data, attack, eps, defense)
    return build_pdf(res, sw, filename)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bars(preds, color):
    return "".join(
        f'<div class="bar"><span>{esc(p["label"])}</span><div class="track"><div class="fill" '
        f'style="width:{p["prob"] * 100:.1f}%;background:{color}"></div></div>'
        f'<span class="v">{p["prob"] * 100:.1f}%</span></div>' for p in preds)


def model_card(key, m, test):
    color = NORMAL_C if key == "normal" else ROBUST_C
    pct = lambda v: f"{v * 100:.1f}%"  # noqa: E731
    if test:
        head = f'<div class="mhead"><h3>{NAMES[key]}</h3></div>'
        flow = f'<span class="pill">{esc(m["clean_label"])} · {pct(m["clean_conf"])}</span>'
        sub, preds = "Top 5 predictions", m["clean"]
    else:
        badge = '<span class="badge bad">Fooled</span>' if m["flipped"] else '<span class="badge ok">Held</span>'
        head = f'<div class="mhead"><h3>{NAMES[key]}</h3>{badge}</div>'
        flow = (f'<span class="pill">{esc(m["clean_label"])} · {pct(m["clean_conf"])}</span><span class="arrow">→</span>'
                f'<span class="pill">{esc(m["attacked_label"])} · {pct(m["attacked_conf"])}</span>')
        sub, preds = "Top 5 after the attack", m["attacked"]
    return (f'<div class="mcard">{head}<div>{flow}</div><p class="muted" style="margin:12px 0 4px">{sub}</p>'
            f'{bars(preds, color)}</div>')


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


def chart(sw, eps_now):
    rows = []
    for k in ("normal", "robust"):
        for e, c, f in zip(sw["eps"], sw[k]["conf"], sw[k]["flipped"]):
            rows.append({"ε (×1/255)": e, "Confidence": c, "Model": NAMES[k],
                         "Answer": "flipped" if f else "kept"})
    df = pd.DataFrame(rows)
    color = alt.Color("Model:N", scale=alt.Scale(domain=list(NAMES.values()), range=[NORMAL_C, ROBUST_C]),
                      legend=alt.Legend(orient="bottom", title=None))
    base = alt.Chart(df).encode(x=alt.X("ε (×1/255):Q", scale=alt.Scale(domain=[0, 16])),
                                y=alt.Y("Confidence:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                                color=color)
    line = base.mark_line(strokeWidth=2.5)
    pts = base.mark_point(size=60, filled=True).encode(
        shape=alt.Shape("Answer:N", scale=alt.Scale(domain=["kept", "flipped"], range=["circle", "cross"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Model", "ε (×1/255)", alt.Tooltip("Confidence:Q", format=".1%"), "Answer"])
    rule = alt.Chart(pd.DataFrame({"x": [eps_now]})).mark_rule(color="#4f46e5", strokeDash=[4, 4], opacity=.6).encode(x="x:Q")
    return (line + pts + rule).properties(height=280)


# ---------------------------------------------------------------- page
st.markdown('<div class="hero"><span class="eyebrow">Interactive demo</span>'
            '<h1>Can a few invisible pixels fool an AI?</h1>'
            '<p>Upload a picture, attack it, and compare a normal image classifier with one hardened by adversarial '
            'training. Both are ResNet-18 models trained on CIFAR-10.</p></div>', unsafe_allow_html=True)

play, learn = st.tabs(["Playground", "Learn"])

with play:
    left, right = st.columns([1, 2.2], gap="large")
    with left:
        st.subheader("Set up")
        st.caption("Works best with a plane, car, bird, cat, deer, dog, frog, horse, ship or truck.")
        up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
        mode = st.radio("What do you want to do?", ["Attack my image", "Test as-is"], horizontal=True,
                        help="Test as-is adds nothing to your picture, e.g. to check one that was already attacked elsewhere.")
        test = mode == "Test as-is"
        if test:
            st.info("Nothing is added to your picture. Both models just classify it, so you can check an image "
                    "that was already attacked somewhere else.")
            attack, eps, defense = "fgsm", 0, "none"
        else:
            attack = ATTACK_LABELS[st.radio("Attack", list(ATTACK_LABELS), horizontal=True,
                                            help="FGSM: one big step. PGD: 10 small steps, stronger. "
                                                 "Random: same-size noise, for comparison.")]
            eps = st.slider("Strength ε (×1/255)", 0, 16, 8,
                            help="The most any pixel may change. 8/255 is about 3% of the brightness range.")
            defense = DEFENSE_LABELS[st.selectbox("Defense on the input", list(DEFENSE_LABELS))]
        st.caption("Each attack is built against the model it is tested on (white-box). "
                   "Images are shrunk to 32×32, the size the models were trained on.")

    with right:
        if up is None:
            st.subheader("How it works")
            c1, c2, c3 = st.columns(3)
            c1.markdown("**1. Add a picture**  \nUpload a photo of a plane, car, bird, cat, deer, dog, frog, horse, ship or truck.")
            c2.markdown("**2. Attack it**  \nPick FGSM or PGD and set the strength. The changes are tiny, often invisible to you.")
            c3.markdown("**3. Compare**  \nSee which model gets fooled, where each one looks, and download a PDF report.")
        else:
            data = up.getvalue()
            if len(data) > 8 * 1024 * 1024:
                st.error("Image is larger than 8 MB.")
                st.stop()
            try:
                with st.spinner("Running…"):
                    res, sw = run_analysis(data, attack, eps, defense)
            except Exception:
                st.error("Could not read that file as an image.")
                st.stop()
            I = res["images"]

            st.markdown(f'<div class="summary">{summary_text(res, test)}</div>', unsafe_allow_html=True)

            st.subheader("What the models see")
            if test:
                st.caption("Your picture, shrunk to 32×32 like the models see it.")
                st.image(I["original"], caption="Your image", width=180)
            else:
                st.caption("The noise is amplified ×10 so you can see it. In the real attacked image it is almost invisible.")
                cols = st.columns(4)
                for col, (k, cap) in zip(cols, [("original", "Original"), ("normal_noise", "Noise added (×10)"),
                                                ("normal_adv", "Attacked · normal model"),
                                                ("robust_adv", "Attacked · robust model")]):
                    col.image(I[k], caption=cap, width="stretch")

            a, b = st.columns(2)
            a.markdown(model_card("normal", res["models"]["normal"], test), unsafe_allow_html=True)
            b.markdown(model_card("robust", res["models"]["robust"], test), unsafe_allow_html=True)

            st.subheader("Where the models look")
            st.caption("Grad-CAM heatmaps. Red areas pushed the model hardest toward its answer.")
            for tab, k in zip(st.tabs(["Normal model", "Robust model"]), ["normal", "robust"]):
                with tab:
                    c = st.columns(4)
                    c[0].image(I[f"{k}_cam_clean"], caption="Your image" if test else "Before attack",
                               width="stretch")
                    if not test:
                        c[1].image(I[f"{k}_cam_adv"], caption="After attack", width="stretch")

            st.subheader("Confidence vs attack strength")
            st.caption("How sure each model stays about its answer as we attack your picture harder. "
                       "Crosses mean the answer flipped at that strength.")
            st.altair_chart(chart(sw, eps), width="stretch")

            name = re.sub(r"[^\w.\- ]", "", up.name or "image")[:60] or "image"
            st.download_button("Download PDF report", make_pdf(data, attack, eps, defense, name),
                               file_name="adversarial-report.pdf", mime="application/pdf", type="primary")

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

Grad-CAM heatmaps in the playground show *where* in the picture the model is looking. After a successful attack the focus often jumps to meaningless areas.

#### Glossary
- **ε (epsilon):** the most any single pixel may change. 8/255 means about 3% of the full brightness range.
- **White-box attack:** the attacker knows the model and its gradients. All attacks here are white-box.
- **Confidence:** the probability the model gives its answer, from 0% to 100%.
- **Robustness:** how well a model keeps the right answer under attack.
- **Grad-CAM:** a heatmap of which image regions most influenced the prediction.
""")

st.markdown('<p class="muted" style="text-align:center;margin-top:2rem">Adversarial ML Lab · by Muhammad Abdullah Ali</p>',
            unsafe_allow_html=True)
