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
app/ml.py        model, FGSM, PGD, defenses, Grad-CAM (same code as the notebook)
app/report.py    PDF report (ReportLab)
app/main.py      FastAPI routes: /api/analyze, /api/sweep, /api/report
static/          index.html (playground), learn.html, styles.css, app.js
models/          clean_model.pt and robust_model.pt (if empty, the server uses the copies one folder up)
Dockerfile       for Hugging Face Spaces or any Docker host
```

## Run on your computer

```bash
pip install -r requirements.txt
uvicorn app.main:app --port 7860
```
Open http://127.0.0.1:7860 and keep the terminal open while you use it (closing it or pressing Ctrl+C stops the site).

The server looks for the models in `models/` first, then in the folder above (the top of the GitHub repo), so you don't need two copies.

## Deploy free on Hugging Face Spaces

1. Sign in at huggingface.co and click **New → Space**.
2. Name it (for example `adversarial-ml-lab`), choose **Docker** → **Blank**, hardware **CPU basic (free)**, then **Create Space**.
3. In the Space, open **Files → Add file → Upload files** and upload everything in this folder, keeping the folders (`app/`, `static/`, `models/`, `Dockerfile`, `requirements.txt`, `README.md`). Put both `.pt` files inside `models/` (copy them from the top folder of the repo if `models/` is empty). The web uploader handles the large model files for you.
4. Click **Commit**. The Space builds for a few minutes, then your site is live at `https://huggingface.co/spaces/<your-username>/<space-name>`.

The free CPU tier sleeps after about 48 hours without visitors and wakes on the next visit (first load then takes about 30 seconds).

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
