import torch, torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as T
import streamlit as st
from PIL import Image

CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
device = "cpu"

def make_model():
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m

@st.cache_resource
def load(path):
    m = make_model()
    m.load_state_dict(torch.load(path, map_location=device))
    return m.eval()

def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()

def pgd(model, x, y, eps, alpha=2/255, steps=10):
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        grad, = torch.autograd.grad(F.cross_entropy(model(x_adv), y), x_adv)
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()

def probs(model, x):
    with torch.no_grad():
        return F.softmax(model(x), 1)[0]

def show(p):
    top = p.topk(3)
    for v, i in zip(top.values, top.indices):
        st.write(f"**{CLASSES[i]}**: {v*100:.1f}%")
        st.progress(float(v))

def big(t):
    return T.ToPILImage()(t[0]).resize((256, 256), Image.NEAREST)

st.set_page_config(page_title="Adversarial Attack Demo", layout="wide")
st.title("Adversarial Attack Demo")
st.write("Upload an image, attack it with tiny pixel changes, and compare a normal model with an adversarially trained (robust) model. Models are trained on CIFAR-10: " + ", ".join(CLASSES) + ".")

normal, robust = load("clean_model.pt"), load("robust_model.pt")

with st.sidebar:
    attack_name = st.radio("Attack", ["FGSM", "PGD"])
    eps = st.slider("Attack strength ε (/255)", 0, 16, 8)
    target = st.radio("Attack is made against", ["Normal model", "Robust model"])

file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
if file:
    img = Image.open(file).convert("RGB")
    x = T.Compose([T.Resize((32, 32)), T.ToTensor()])(img).unsqueeze(0)
    attacker = normal if target == "Normal model" else robust
    y = attacker(x).argmax(1)
    attack = fgsm if attack_name == "FGSM" else pgd
    x_adv = attack(attacker, x, y, eps / 255) if eps > 0 else x
    noise = ((x_adv - x) * 10 + 0.5).clamp(0, 1)

    c1, c2, c3 = st.columns(3)
    c1.image(big(x), caption="Original (32x32)")
    c2.image(big(noise), caption="Added noise (x10)")
    c3.image(big(x_adv), caption=f"Attacked ({attack_name}, ε={eps}/255)")

    st.subheader("Predictions")
    cols = st.columns(4)
    for col, (title, m, inp) in zip(cols, [
        ("Normal, original", normal, x), ("Normal, attacked", normal, x_adv),
        ("Robust, original", robust, x), ("Robust, attacked", robust, x_adv)]):
        with col:
            st.markdown(f"#### {title}")
            show(probs(m, inp))
