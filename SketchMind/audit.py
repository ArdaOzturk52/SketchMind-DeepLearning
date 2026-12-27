from collections import Counter
import csv, hashlib
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from config import CLASSES

root = Path("full")
rows = list(csv.DictReader(open(root / "manifest.csv")))
for key in ["key_id", "pixel_sha256"]:
    assert len(set(r[key] for r in rows)) == len(rows) == 100000
counts = Counter((r["class"], int(r["split"])) for r in rows)
assert all(counts[c, s] == v for c in CLASSES for s, v in enumerate([4000, 500, 500]))
a = np.load(root / "data.npz")
images = a["image"]
assert all(
    hashlib.sha256(im.tobytes()).hexdigest() == r["pixel_sha256"]
    for im, r in zip(images, rows, strict=True)
)
train = np.array([int(r["length"]) for r in rows if r["split"] == "0"])
print(
    "Train quantiles", np.quantile(train, [0, 0.5, 0.9, 0.95, 0.99, 1], method="higher")
)
print("Manifest", hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest())
fig, axes = plt.subplots(4, 5, figsize=(10, 9))
for i, ax in enumerate(axes.flat):
    b = np.where((a["label"] == i) & (a["split"] == 0))[0][0]
    ax.imshow(images[b, 0], cmap="gray")
    ax.axis("off")
    ax.set_title(CLASSES[i])
fig.tight_layout()
fig.savefig("samples.png", dpi=140)
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].hist(train, bins=80)
axes[0].axvline(a["sequence"].shape[1], color="red")
axes[0].set(xlabel="Nokta sayısı", ylabel="Eğitim örneği")
for s, title, left in [(0, "Eğitim", 0), (1, "Doğrulama", 4000), (2, "Test", 4500)]:
    axes[1].barh(CLASSES, [counts[c, s] for c in CLASSES], left=left, label=title)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=3)
fig.tight_layout()
fig.savefig("distribution.png", dpi=140)
pilot = list(csv.DictReader(open("pilot/manifest.csv")))
for key in ["key_id", "pixel_sha256"]:
    assert set(r[key] for r in rows).isdisjoint(r[key] for r in pilot)
print("Pilot overlap: 0 IDs, 0 rasters")
