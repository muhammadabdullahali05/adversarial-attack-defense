"""Re-measure the fixed benchmark shown on the Model Results page.

Run from the website folder:  python tools/benchmark.py [--data DIR] [--n 1000] [--seed 0]
Accuracy (%) of both models on N random CIFAR-10 test images: clean, FGSM eps=8/255,
PGD eps=8/255 (10 steps, alpha 2/255) and PGD followed by JPEG (quality 60). White-box, true labels.
"""
import argparse
import os
import sys
import tempfile

import torch
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from app import ml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(tempfile.gettempdir(), "cifar10"))
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

test = datasets.CIFAR10(args.data, train=False, download=True, transform=transforms.ToTensor())
g = torch.Generator().manual_seed(args.seed)
idx = torch.randperm(len(test), generator=g)[:args.n].tolist()
X = torch.stack([test[i][0] for i in idx])
Y = torch.tensor([test[i][1] for i in idx])
eps = 8 / 255


for key, m in ml.get_models().items():
    res = {"clean": [], "fgsm": [], "pgd": [], "pgd+jpeg": []}
    for s in range(0, len(X), 100):
        x, y = X[s:s + 100], Y[s:s + 100]
        with torch.no_grad():
            res["clean"].append((m(x).argmax(1) == y).sum().item())
        xf = ml.fgsm(m, x, y, eps)
        xp = ml.pgd(m, x, y, eps)
        with torch.no_grad():
            res["fgsm"].append((m(xf).argmax(1) == y).sum().item())
            res["pgd"].append((m(xp).argmax(1) == y).sum().item())
            res["pgd+jpeg"].append((m(ml.defend(xp, "jpeg")).argmax(1) == y).sum().item())
    print(key, {k: round(sum(v) / len(X) * 100, 1) for k, v in res.items()})
