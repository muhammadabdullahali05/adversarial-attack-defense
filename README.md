<h1 align="center">Adversarial ML Lab</h1>

<p align="center">
  How much can a photo change before a classifier changes its mind?
</p>

<p align="center">
  <a href="https://adversarial-attack-defense-hhqs4tdmu4cq6mevidwdft.streamlit.app/"><strong>Open the live lab</strong></a>
  &nbsp; · &nbsp;
  <a href="https://ai-project-xeik6jqzvxevu53zwyncef.streamlit.app/">Quick demo</a>
  &nbsp; · &nbsp;
  <a href="#run-locally">Run locally</a>
  &nbsp; · &nbsp;
  <a href="website/README.md#api">API guide</a>
</p>

<p align="center">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="CIFAR-10 dataset" src="https://img.shields.io/badge/Dataset-CIFAR--10-235789?style=flat-square">
  <img alt="ResNet-18 architecture" src="https://img.shields.io/badge/Model-ResNet--18-08776C?style=flat-square">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-B9283A?style=flat-square&logo=streamlit&logoColor=white">
</p>

Upload a photo and compare two **ResNet-18** classifiers trained on **CIFAR-10**. One learned from clean images. The other also saw adversarial examples during training. The lab shows how each model responds to small, deliberate changes in the image.

## Try one experiment

1. **Choose a photo** of a cat, dog or another CIFAR-10 class. Select **Test as-is** and turn off input defenses. Check whether both models identify it correctly.
2. **Select Attack my image** and choose **FGSM**. Set the strength to **8**. Each red, green or blue value can change by up to 8 levels on a scale of 0–255.
3. **Switch to PGD** at the same strength. Compare the top predictions and check how much confidence each model retains in its original answer.
4. **Try random noise** at the same strength. Does it change either prediction as much as FGSM or PGD did?

> If Streamlit says the app is asleep, select **Wake up** and give it a moment to start. You don’t need an API key.

## How to read the results

| What the lab shows | What to look for |
| --- | --- |
| **Fooled / Held** | “Fooled” means the top prediction changed. “Held” means it stayed the same. Check the true label to judge correctness. |
| **Top five predictions** | See which classes gained confidence and whether the original class still ranks near the top. |
| **Noise and images** | Compare the original with each modified image. The lab amplifies the noise **10×** so you can see the changes. |
| **Grad-CAM** | Compare the regions that contributed to each predicted class before and after the change. |
| **Confidence curve** | Follow the score for the original class as the strength increases from 0 to 16 in steps of 2. |

For example, if a cat photo changes from **dog** to **cat**, the lab records a prediction change even though the second answer is correct. Two models can also disagree on an untouched photo. Disagreement alone cannot establish that someone attacked the image.

Try **JPEG compression** or **light blur** to see how preprocessing affects the output. Download a **PDF report** to save the comparison, or open the **Learn** tab for the concepts behind it.

## How the experiment works

Both models receive the same original image, resized to **32 × 32 RGB**. The lab creates a separate adversarial example for each model using that model’s own original prediction. The two modified images can therefore differ.

| Method | How it changes the image |
| --- | --- |
| **FGSM** · Fast Gradient Sign Method | Takes one step using the model’s gradient. |
| **PGD** · Projected Gradient Descent | Starts from a random change, then takes 10 steps of 2/255. Each step stays within the allowed range around the original image. |
| **Random noise** | Changes channel values at random without consulting the model. |

The strength slider sets **ε**, the maximum change per color channel before optional preprocessing. A setting of 8 corresponds to **ε = 8/255**. The lab applies JPEG or blur after generating the modified image.

<details>
<summary><strong>Training and evaluation</strong></summary>

| Checkpoint | Training |
| --- | --- |
| `clean_model.pt` | Standard training for 15 epochs with data augmentation, SGD and a OneCycle learning-rate schedule |
| `robust_model.pt` | Adversarial training on clean images and FGSM examples at ε = 8/255 |

The training experiment compares accuracy on clean CIFAR-10 test images and on images modified with FGSM or 10-step PGD at ε = 8/255. It also tests **transferability** by generating an example with one model and evaluating that same example on the other.

The interactive lab measures prediction changes on individual uploads. Measuring test accuracy requires labeled examples across the test set.

</details>

<details>
<summary><strong>Which images work best?</strong></summary>

Choose a clear photo with one main subject. The models can only predict these ten classes.

**Airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.**

An image outside these categories still receives one of the ten labels. Resizing can also remove details that help identify the subject.

</details>

## Run locally

Install Git and Python. The repository includes both model checkpoints, so you can run inference without retraining.

```bash
git clone https://github.com/muhammadabdullahali05/adversarial-attack-defense.git
cd adversarial-attack-defense
python -m venv .venv
```

Activate the virtual environment using the command for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

**Full Streamlit lab**

```bash
cd website
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL printed in the terminal. Press `Ctrl+C` to stop the server.

<details>
<summary><strong>FastAPI website or quick demo</strong></summary>

Start each option from the repository root with the virtual environment active. If you’re inside `website/`, run `cd ..` first.

**FastAPI website**

```bash
cd website
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 7860
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The [API guide](website/README.md#api) covers analysis, confidence sweeps and PDF reports.

**Quick Streamlit demo**

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

</details>

<details>
<summary><strong>Deploy a copy on Streamlit Community Cloud</strong></summary>

Fork this repository and select your fork in [Streamlit Community Cloud](https://share.streamlit.io/). Use the `main` branch and choose `website/streamlit_app.py` for the full lab or `app.py` for the quick demo.

</details>

## Explore the code

| File | Purpose |
| --- | --- |
| [`website/app/ml.py`](website/app/ml.py) | Model loading, attacks, input defenses, Grad-CAM and confidence curves |
| [`website/streamlit_app.py`](website/streamlit_app.py) | Full Streamlit interface |
| [`website/app/main.py`](website/app/main.py) | FastAPI endpoints |
| [`website/static/`](website/static/) | HTML, CSS and JavaScript for the FastAPI website |
| [`website/app/report.py`](website/app/report.py) | PDF generation with ReportLab |
| [`website/Dockerfile`](website/Dockerfile) | Container configuration |
| [`app.py`](app.py) | Lightweight Streamlit demo |

## License

This project is released under the [MIT License](LICENSE).

---

Built by [**Muhammad Abdullah Ali**](https://github.com/muhammadabdullahali05)
