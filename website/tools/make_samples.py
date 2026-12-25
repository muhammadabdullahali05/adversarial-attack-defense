"""Pick real CIFAR-10 test images for the app's sample gallery.

Run from the website folder:  python tools/make_samples.py [--data DIR]
Downloads CIFAR-10 with torchvision (about 170 MB, kept outside the repo by default), then for each class
below picks the first test image that BOTH models classify correctly, and writes
assets/samples/<class>.png (32x32) and assets/samples/manifest.json.
"""
import argparse
import json
import os
import sys
import tempfile

import torch
from torchvision import datasets, transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from app import ml  # noqa: E402

WANTED = ["cat", "ship", "frog", "automobile", "airplane"]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(tempfile.gettempdir(), "cifar10"))
args = ap.parse_args()

test = datasets.CIFAR10(args.data, train=False, download=True, transform=transforms.ToTensor())
models = ml.get_models()
out_dir = os.path.join(os.path.dirname(HERE), "assets", "samples")
os.makedirs(out_dir, exist_ok=True)
manifest = []
for name in WANTED:
    want = ml.CLASSES.index(name)
    for i in range(len(test)):
        x, y = test[i]
        if y != want:
            continue
        x = x.unsqueeze(0)
        with torch.no_grad():
            ok = all(ml.probs(m, x).argmax().item() == y for m in models.values())
        if ok:
            fname = f"{name}.png"
            transforms.ToPILImage()(x[0]).save(os.path.join(out_dir, fname))
            manifest.append({"file": fname, "label": name, "cifar10_test_index": i})
            print(f"{name}: test image #{i}")
            break
with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print("wrote", out_dir)
