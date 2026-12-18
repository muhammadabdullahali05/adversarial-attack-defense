# Adversarial Attacks & Defense on CIFAR-10

Can a few invisible pixel changes fool an AI? This project shows that they can, and how **adversarial training** makes an image classifier much harder to fool.

**Live Streamlit app:** [Open the app](https://ai-project-xeik6jqzvxevu53zwyncef.streamlit.app/)

The project has two parts that share the same two trained models:

| Part | What it is | Where it runs |
|------|------------|---------------|
| **Streamlit app** (`app.py`) | A quick demo: upload an image, attack it, compare both models | Streamlit Cloud (link above) |
| **Adversarial ML Lab website** (`website/`) | A full website with more features (see below) | Hugging Face Spaces or any Docker host |

Both run on their own and don't affect each other.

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

## The website: Adversarial ML Lab
- **Attack my image**: pick FGSM, PGD or random noise and set the strength ε.
- **Test as-is**: check a picture without adding anything, for example one that was already attacked somewhere else.
- Side-by-side predictions with top-5 confidence bars and a "Fooled / Held" verdict for each model.
- Grad-CAM heatmaps showing where each model looks.
- Confidence vs attack strength chart (ε from 0 to 16).
- Input defenses: JPEG compression or light blur.
- One-click **PDF report**, and a **Learn** page that explains adversarial attacks in plain words.

Built with FastAPI (Python) and plain HTML/CSS/JS. No API key is needed: the server loads the `.pt` model files itself. Details are in [`website/README.md`](website/README.md).

## Project files
```
app.py              Streamlit app
requirements.txt    Streamlit app dependencies
clean_model.pt      normally trained model
robust_model.pt     adversarially trained model
website/            Adversarial ML Lab website (FastAPI + HTML/CSS/JS, Dockerfile)
```

## Run locally

Get the code:
```bash
git clone https://github.com/muhammadabdullahali05/adversarial-attack-defense.git
cd adversarial-attack-defense
```

Streamlit app:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Website:
```bash
cd website
pip install -r requirements.txt
uvicorn app.main:app --port 7860
```
Then open http://127.0.0.1:7860 and keep the terminal open while you use it.

## Tech stack
Python · PyTorch · Torchvision · Streamlit · FastAPI · ReportLab · Google Colab (T4 GPU)

## Author
**Muhammad Abdullah Ali** · [GitHub](https://github.com/muhammadabdullahali05)
