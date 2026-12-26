"""Measure Accuracy, Precision, Recall and F1 for both models and save them for the app.

Run from the website folder:  python tools/metrics.py [--data DIR] [--n 1000] [--seed 0]
Uses the same N random CIFAR-10 test images as tools/benchmark.py (same seed), white-box
attacks with eps = 8/255 against the true labels. Precision, recall and F1 are macro averages
over the 10 classes. Writes assets/metrics.json, which the Model Results page reads.
"""
import argparse
import json
import os
import sys
import tempfile
from datetime import date

import numpy as np
import torch
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from app import ml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(tempfile.gettempdir(), "cifar10"))
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=os.path.join(ROOT, "assets", "metrics.json"))
args = ap.parse_args()

test = datasets.CIFAR10(args.data, train=False, download=True, transform=transforms.ToTensor())
g = torch.Generator().manual_seed(args.seed)
idx = torch.randperm(len(test), generator=g)[:args.n].tolist()
X = torch.stack([test[i][0] for i in idx])
Y = torch.tensor([test[i][1] for i in idx])
EPS = 8 / 255
K = len(ml.CLASSES)


def scores(y, p):
    cm = np.zeros((K, K), dtype=int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(K), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(K), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    r = lambda v: round(float(v) * 100, 1)  # noqa: E731
    return {
        "accuracy": r(tp.sum() / cm.sum()),
        "precision": r(prec.mean()), "recall": r(rec.mean()), "f1": r(f1.mean()),
        "per_class": {c: {"precision": r(prec[i]), "recall": r(rec[i]), "f1": r(f1[i]),
                          "support": int(cm[i].sum())} for i, c in enumerate(ml.CLASSES)},
        "confusion": cm.tolist(),
    }


out = {"n_images": len(X), "seed": args.seed, "eps_255": 8, "pgd_steps": 10,
       "classes": ml.CLASSES, "measured_on": date.today().isoformat(), "models": {}}
for key, m in ml.get_models().items():
    preds = {"clean": [], "fgsm": [], "pgd": [], "pgd+jpeg": []}
    for s in range(0, len(X), 100):
        x, y = X[s:s + 100], Y[s:s + 100]
        xf = ml.fgsm(m, x, y, EPS)
        xp = ml.pgd(m, x, y, EPS)
        with torch.no_grad():
            preds["clean"] += m(x).argmax(1).tolist()
            preds["fgsm"] += m(xf).argmax(1).tolist()
            preds["pgd"] += m(xp).argmax(1).tolist()
            preds["pgd+jpeg"] += m(ml.defend(xp, "jpeg")).argmax(1).tolist()
    out["models"][key] = {t: scores(Y.tolist(), p) for t, p in preds.items()}
    print(key, {t: {k: v for k, v in s.items() if k in ("accuracy", "precision", "recall", "f1")}
                for t, s in out["models"][key].items()})

with open(args.out, "w") as f:
    json.dump(out, f, indent=1)
print("saved", args.out)
