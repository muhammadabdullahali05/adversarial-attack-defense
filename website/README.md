---
title: Adversarial ML Lab
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Adversarial ML Lab

**Live website:** https://adversarial-attack-defense-hhqs4tdmu4cq6mevidwdft.streamlit.app/

A website that shows how tiny, invisible pixel changes fool an image classifier, and how adversarial training defends against it. Two ResNet-18 models trained on CIFAR-10: a **normal** model and a **robust** (adversarially trained) one.

**Features**
- **Attack my image**: upload an image, pick an attack (FGSM, PGD, or random noise for comparison) and its strength ε.
- **Test as-is**: check a picture without adding any attack, for example one that was already attacked somewhere else. If the two models disagree, the normal model was probably fooled.
- Side-by-side predictions with top-5 confidence bars and a "Fooled / Held" verdict for each model.
- Original, amplified noise, and attacked images.
- Grad-CAM heatmaps: where each model looks before and after the attack.
- Confidence vs attack strength chart (ε from 0 to 16).
- Input defenses toggle: JPEG compression or light blur.
- One-click **PDF report** of the whole analysis.
- A **Learn** page explaining adversarial attacks in plain words.

## How it is built (no API key needed)

```
Browser (HTML/CSS/JS)  ──upload image──►  FastAPI server (Python)
                                           │ loads clean_model.pt + robust_model.pt with PyTorch
                                           │ runs the attack, Grad-CAM, PDF
                       ◄──JSON / PDF───────┘
```

Your trained models are just files. The server loads them directly with `torch.load`, the same way your Streamlit app does, so there is no outside AI service and no API key. One server serves both the website and the `/api/...` endpoints.

```
streamlit_app.py the Streamlit version (this is what runs on the live website)
ui/              design system for the Streamlit app: theme.py (colours, CSS), components.py, charts.py (Altair)
assets/samples/  real CIFAR-10 test images used as samples, with manifest.json
assets/metrics.json  measured Accuracy, Precision, Recall, F1 and confusion matrices (from tools/metrics.py)
tools/           make_samples.py (rebuilds the samples), benchmark.py (re-measures Model Results) and
                 metrics.py (measures Accuracy, Precision, Recall and F1 for both models)
app/ml.py        model, FGSM, PGD, defenses, Grad-CAM (same code as the notebook)
app/report.py    PDF report (ReportLab)
app/main.py      FastAPI routes: /api/analyze, /api/sweep, /api/report
static/          index.html (playground), learn.html, styles.css, app.js
models/          clean_model.pt and robust_model.pt (if empty, the server uses the copies one folder up)
Dockerfile       for any Docker host
```

## Run on your computer

The easy way (Streamlit). Run it from the top of the repo so the theme in `.streamlit/config.toml` is used:
```bash
pip install -r website/requirements.txt
streamlit run website/streamlit_app.py
```
The app follows your device's light or dark setting. You can also switch it in the app menu (⋮ at the top right) under Settings.

To rebuild the sample images, re-check the benchmark numbers or re-measure the metrics (downloads CIFAR-10, about 170 MB, to a temp folder):
```bash
cd website
python tools/make_samples.py
python tools/benchmark.py
python tools/metrics.py      # writes assets/metrics.json, shown on the Model Results page
```

Or the FastAPI + HTML version:
```bash
uvicorn app.main:app --port 7860
```
Open http://127.0.0.1:7860 and keep the terminal open while you use it (closing it or pressing Ctrl+C stops the site).

The server looks for the models in `models/` first, then in the folder above (the top of the GitHub repo), so you don't need two copies.

## Deploy free on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
2. Pick the repo `muhammadabdullahali05/adversarial-attack-defense`, branch `main`, main file path `website/streamlit_app.py`.
3. Click **Deploy**. The first build takes a few minutes because it installs PyTorch.

The free tier puts the app to sleep when nobody uses it; the next visitor clicks a button to wake it up.

Hugging Face Docker Spaces now need a paid plan, so the `Dockerfile` is meant for other Docker hosts.

## API

All endpoints take a form upload: `image` (file), `attack` (`fgsm` | `pgd` | `noise`), `eps` (0 to 16, in 1/255), `defense` (`none` | `jpeg` | `blur`).

Use `eps=0` for "Test as-is" (no attack added).

| Endpoint | Returns |
|---|---|
| `POST /api/analyze` | predictions for both models, verdicts, images (base64 PNG) |
| `POST /api/sweep` | confidence for ε = 0, 2, …, 16 for both models |
| `POST /api/report` | PDF report |

Part of the [adversarial-attack-defense](https://github.com/muhammadabdullahali05/adversarial-attack-defense) repo, which also has the Streamlit version.

Author: **Muhammad Abdullah Ali**
