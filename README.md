# Adversarial Attacks & Defense on CIFAR-10

**Live demo:** [Open the app](https://ai-project-xeik6jqzvxevu53zwyncef.streamlit.app/)

This project shows how tiny, invisible pixel changes (adversarial attacks) can fool an image classifier, and how **adversarial training** makes a model more robust.

## What it does
- Trains a **ResNet-18** on CIFAR-10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).
- Attacks it with **FGSM** and **PGD**, which add noise of at most ε per pixel.
- Trains a second, **robust model** on clean + FGSM images (adversarial training).
- Tests **transferability**: attacks made on one model used to fool another.
- A **Streamlit web app**: upload an image, choose the attack and its strength, and compare both models side by side.

## How it works
| Step | Description |
|------|-------------|
| 1. Normal training | ResNet-18, 15 epochs, SGD + OneCycle LR, data augmentation |
| 2. Attack | FGSM (one step) and PGD (10 steps), ε up to 8/255 |
| 3. Defense | Adversarial training with FGSM examples, ε = 8/255 |
| 4. Compare | Accuracy on clean, FGSM and PGD test images |

## Results
| Model | Clean | FGSM (8/255) | PGD (8/255) |
|-------|-------|--------------|-------------|
| Normal | xx% | xx% | xx% |
| Robust | xx% | xx% | xx% |

*(Fill in with the numbers from the notebook's Phase 3 cell.)*

## Project files
- `app.py`: Streamlit web app
- `clean_model.pt`: normally trained model
- `robust_model.pt`: adversarially trained model
- `requirements.txt`: dependencies

## Run locally
```bash
git clone https://github.com/muhammadabdullahali05/AI-Project-.git
cd AI-Project-
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack
Python · PyTorch · Torchvision · Streamlit · Google Colab (T4 GPU)

## Author
**Muhammad Abdullah Ali** · [GitHub](https://github.com/muhammadabdullahali05)
