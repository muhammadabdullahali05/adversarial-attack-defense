# Adversarial Attacks & Defense on CIFAR-10

Can a few invisible pixel changes fool an AI? This project shows that they can, and how **adversarial training** makes an image classifier much harder to fool.

## 🚀 Live demo

- **Live website (Adversarial ML Lab):** https://adversarial-attack-defense-hhqs4tdmu4cq6mevidwdft.streamlit.app/
- **Live Streamlit app (simple version):** https://ai-project-xeik6jqzvxevu53zwyncef.streamlit.app/

Upload a picture, attack it with FGSM or PGD, and watch a normal model get fooled while the robust model holds its answer. No sign-up or API key needed.

> The free Streamlit tier puts the app to sleep when nobody uses it. If you see a "wake up" button, click it and wait about 30 seconds.

## What you can do in the app
- **Attack my image**: pick FGSM, PGD or random noise and set the strength ε (0 to 16, in 1/255).
- **Test as-is**: check a picture without adding anything, for example one that was already attacked somewhere else. If the two models disagree, the normal model was probably fooled.
- Side-by-side predictions with top-5 confidence bars and a **Fooled / Held** verdict for each model.
- The original image, the amplified noise, and the attacked images.
- **Grad-CAM heatmaps** showing where each model looks before and after the attack.
- A **confidence vs attack strength** chart.
- Input defenses: **JPEG compression** or **light blur**.
- One-click **PDF report** of the whole analysis.
- A **Learn** tab that explains adversarial attacks in plain words.

## What the project does
- Trains a **ResNet-18** on CIFAR-10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
- Attacks it with **FGSM** (one step) and **PGD** (10 steps), which change each pixel by at most ε.
- Trains a second, **robust model** on clean + FGSM images (adversarial training, ε = 8/255).
- Compares the two models on clean and attacked images, and tests **transferability** (attacks made on one model used against another).

## How it works
| Step | Description |
|------|-------------|
| 1. Normal training | ResNet-18, 15 epochs, SGD + OneCycle LR, data augmentation |
| 2. Attack | FGSM and PGD, ε up to 8/255 |
| 3. Defense | Adversarial training with FGSM examples, ε = 8/255 |
| 4. Compare | Accuracy on clean, FGSM and PGD test images |

## Results
| Model | Clean | FGSM (8/255) | PGD (8/255) |
|-------|-------|--------------|-------------|
| Normal | xx% | xx% | xx% |
| Robust | xx% | xx% | xx% |

*(Numbers come from the Phase 3 cell of the training notebook.)*

## Three ways to run it
All three use the same two trained models (`clean_model.pt`, `robust_model.pt`) and don't affect each other.

| Version | File | Where it runs |
|---------|------|---------------|
| **Adversarial ML Lab (Streamlit)** | `website/streamlit_app.py` | [Streamlit Cloud](https://adversarial-attack-defense-hhqs4tdmu4cq6mevidwdft.streamlit.app/) (the live demo above) |
| **Adversarial ML Lab (website)** | `website/` (FastAPI + HTML/CSS/JS) | Hugging Face Spaces or any Docker host, see [`website/README.md`](website/README.md) |
| **Quick demo** | `app.py` | [Streamlit Cloud](https://ai-project-xeik6jqzvxevu53zwyncef.streamlit.app/) (simple version) |

## Project files
```
app.py                     quick Streamlit demo
requirements.txt           quick demo dependencies
clean_model.pt             normally trained model
robust_model.pt            adversarially trained model
website/
  streamlit_app.py         Adversarial ML Lab, Streamlit version (live demo)
  app/ml.py                model, FGSM, PGD, defenses, Grad-CAM
  app/report.py            PDF report
  app/main.py              FastAPI routes for the website version
  static/                  website pages (HTML/CSS/JS)
  requirements.txt         dependencies for both Lab versions
  Dockerfile               for Hugging Face Spaces or any Docker host
```

## Run locally

Get the code:
```bash
git clone https://github.com/muhammadabdullahali05/adversarial-attack-defense.git
cd adversarial-attack-defense
```

Adversarial ML Lab (Streamlit):
```bash
cd website
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Adversarial ML Lab (website):
```bash
cd website
pip install -r requirements.txt
uvicorn app.main:app --port 7860
```
Then open http://127.0.0.1:7860 and keep the terminal open while you use it.

Quick demo:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy your own copy on Streamlit Cloud
1. Fork this repo on GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, and pick your fork.
3. Set the branch to `main` and the main file path to `website/streamlit_app.py`.
4. Click **Deploy**. The first build takes a few minutes because it installs PyTorch.

## Tech stack
Python · PyTorch · Torchvision · Streamlit · Altair · FastAPI · ReportLab · Google Colab (T4 GPU)

## Author
**Muhammad Abdullah Ali** · [GitHub](https://github.com/muhammadabdullahali05)
