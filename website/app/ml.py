"""Model loading, attacks, defenses and Grad-CAM.

Everything here matches the notebook (Adversarial_ML_Project_v2.ipynb):
same ResNet-18 for 32x32 CIFAR-10, same FGSM/PGD, inputs in [0, 1] with no normalization.
"""
import base64
import io
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image, ImageFilter

torch.set_num_threads(max(1, os.cpu_count() or 1))
DEVICE = "cpu"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "models"))
ATTACKS = ["fgsm", "pgd", "noise"]
DEFENSES = ["none", "jpeg", "blur"]


# ---------------------------------------------------------------- model
def make_model():
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def load_model(filename):
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):  # in the GitHub repo the .pt files sit one folder up, next to app.py
        path = os.path.join(os.path.dirname(__file__), "..", "..", filename)
    m = make_model()
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.eval()


MODELS = {}


def get_models():
    if not MODELS:
        MODELS["normal"] = load_model("clean_model.pt")
        MODELS["robust"] = load_model("robust_model.pt")
    return MODELS


# ---------------------------------------------------------------- attacks
def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, alpha=2 / 255, steps=10):
    torch.manual_seed(0)  # same result every time for the same image
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        grad, = torch.autograd.grad(F.cross_entropy(model(x_adv), y), x_adv)
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def random_noise(model, x, y, eps):
    """Baseline: random +/- eps noise of the same size. Shows that *random* noise barely matters."""
    g = torch.Generator().manual_seed(0)
    sign = torch.randint(0, 2, x.shape, generator=g).float() * 2 - 1
    return (x + eps * sign).clamp(0, 1)


ATTACK_FNS = {"fgsm": fgsm, "pgd": pgd, "noise": random_noise}
ATTACK_NAMES = {"fgsm": "FGSM", "pgd": "PGD (10 steps)", "noise": "Random noise"}


# ---------------------------------------------------------------- defenses (input pre-processing)
def _pil_map(x, fn):
    return torch.stack([T.ToTensor()(fn(T.ToPILImage()(xi))) for xi in x])


def _jpeg(img, quality=60):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def defend(x, kind):
    if kind == "jpeg":
        return _pil_map(x, _jpeg)
    if kind == "blur":
        return _pil_map(x, lambda im: im.filter(ImageFilter.GaussianBlur(0.6)))
    return x


DEFENSE_NAMES = {"none": "None", "jpeg": "JPEG compression", "blur": "Light blur"}


# ---------------------------------------------------------------- inference helpers
@torch.no_grad()
def probs(model, x):
    return F.softmax(model(x), 1)[0]


def top(p, k=5):
    v, i = p.topk(k)
    return [{"label": CLASSES[j], "prob": round(float(s), 4)} for s, j in zip(v, i)]


def grad_cam(model, x, cls):
    """Grad-CAM on layer4 without hooks (stateless, so it is safe with many users)."""
    m = model
    f = m.relu(m.bn1(m.conv1(x)))
    f = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(f)))))
    f.retain_grad()
    out = m.fc(torch.flatten(m.avgpool(f), 1))
    grad, = torch.autograd.grad(out[0, cls], f)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(256, 256), mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().numpy()


# ---------------------------------------------------------------- image helpers
to_x = T.Compose([T.Resize((32, 32)), T.ToTensor()])


def load_image(data: bytes):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    return to_x(img).unsqueeze(0)


def tensor_to_pil(x, size=256):
    arr = (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


def noise_to_pil(x, x_adv, size=256):
    return tensor_to_pil(((x_adv - x) * 10 + 0.5).clamp(0, 1), size)


def _colormap(v):
    """Small 'jet'-style colormap: 0 -> blue, 0.5 -> green/yellow, 1 -> red."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def cam_overlay(x, cam):
    base = np.asarray(tensor_to_pil(x)).astype(np.float32) / 255
    out = 0.55 * base + 0.45 * _colormap(cam)
    return Image.fromarray((out * 255).astype(np.uint8))


def pil_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- main analysis
def analyze(x, attack="fgsm", eps_255=8, defense="none", with_images=True):
    """Attack each model with an attack built against *that* model (white-box)."""
    eps = eps_255 / 255
    fn = ATTACK_FNS[attack]
    result = {"attack": attack, "attack_name": ATTACK_NAMES[attack], "eps": eps_255,
              "defense": defense, "defense_name": DEFENSE_NAMES[defense], "models": {}, "images": {}}
    if with_images:
        result["images"]["original"] = tensor_to_pil(x)
    for name, m in get_models().items():
        p = probs(m, x)
        y = p.argmax().view(1)  # attack the model's own prediction
        xa = fn(m, x, y, eps) if eps > 0 else x.clone()
        xd = defend(xa, defense)
        pa = probs(m, xd)
        k0, k1 = int(p.argmax()), int(pa.argmax())
        info = {
            "clean": top(p), "attacked": top(pa),
            "clean_all": top(p, len(CLASSES)), "attacked_all": top(pa, len(CLASSES)),  # all 10 classes, for charts
            "clean_label": CLASSES[k0], "clean_conf": round(float(p[k0]), 4),
            "attacked_label": CLASSES[k1], "attacked_conf": round(float(pa[k1]), 4),
            "conf_drop": round(float(p[k0] - pa[k0]), 4),
            "flipped": k0 != k1,
            "linf": round(float((xa - x).abs().max()) * 255, 2),
        }
        result["models"][name] = info
        if with_images:
            result["images"][f"{name}_adv"] = tensor_to_pil(xd)  # what the model sees (after any defense)
            result["images"][f"{name}_raw"] = tensor_to_pil(xa)  # adversarial image before the defense
            result["images"][f"{name}_noise"] = noise_to_pil(x, xa)
            result["images"][f"{name}_cam_clean"] = cam_overlay(x, grad_cam(m, x, k0))
            result["images"][f"{name}_cam_adv"] = cam_overlay(xd, grad_cam(m, xd, k1))
    return result


def sweep(x, attack="fgsm", defense="none", strengths=range(0, 17, 2)):
    """Confidence in the original prediction as the attack gets stronger."""
    fn = ATTACK_FNS[attack]
    out = {"eps": list(strengths)}
    for name, m in get_models().items():
        p = probs(m, x)
        y = p.argmax().view(1)
        conf, flips = [], []
        for s in strengths:
            xa = defend(fn(m, x, y, s / 255) if s > 0 else x, defense)
            pa = probs(m, xa)
            conf.append(round(float(pa[y]), 4))
            flips.append(int(pa.argmax()) != int(y))
        out[name] = {"conf": conf, "flipped": flips}
    return out
