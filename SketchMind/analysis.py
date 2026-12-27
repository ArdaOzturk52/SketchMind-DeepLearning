"""Recompute all test metrics and paired contrasts from archived predictions."""

from pathlib import Path
import csv, json
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from config import CLASSES as names

import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
models = ["CNN", "LSTM", "GRU", "Hybrid"]
summary = {r["model"]: r for r in csv.DictReader(open(root / "comparison.csv"))}
correct = {}
hist = {}
metrics = {}
mat = {}
for model in models:
    path = root / model
    y, p = np.loadtxt(path / "predictions.csv", skiprows=1, delimiter=",", dtype=int).T
    assert np.array_equal(y, np.repeat(np.arange(20), 500))
    correct[model] = p == y
    r = metrics[model] = json.loads((path / "metrics.json").read_text())
    recomputed = classification_report(y, p, target_names=names, output_dict=True)
    for key in names + ["macro avg"]:
        for k in recomputed[key]:
            assert abs(recomputed[key][k] - r[key][k]) < 1e-10
    assert r["accuracy"] == recomputed["accuracy"] == float(summary[model]["accuracy"])
    for field, key in zip(
        ["macro_precision", "macro_recall", "macro_f1"],
        ["precision", "recall", "f1-score"],
    ):
        assert abs(float(summary[model][field]) - r["macro avg"][key]) < 1e-10
    h = hist[model] = np.array(json.loads((path / "history.json").read_text()))
    assert h[:, 2].argmin() + 1 == r["best_epoch"] and np.isclose(
        h[:, 4].sum(), r["seconds"]
    )
    cm = mat[model] = confusion_matrix(y, p)
    np.savetxt(
        path / "matrix.csv",
        cm,
        fmt="%d",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(np.sqrt(cm), cmap="Blues")
    ax.set_xticks(range(20), names, rotation=60, ha="right")
    ax.set_yticks(range(20), names)
    ax.set(xlabel="Tahmin", ylabel="Gerçek sınıf", title=model)
    for i, j in zip(*cm.nonzero()):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if i == j else "#143252",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(path / "matrix.png", dpi=145)
    plt.close(fig)
    print(
        model,
        sorted(
            [
                (int(cm[i, j]), names[i], names[j])
                for i, j in zip(*cm.nonzero())
                if i != j
            ],
            reverse=True,
        )[:4],
    )
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for j in range(2):
        ax[j].plot(np.arange(len(h)) + 1, h[:, j], label="Eğitim")
        ax[j].plot(np.arange(len(h)) + 1, h[:, j + 2], label="Doğrulama")
        ax[j].axvline(r["best_epoch"], ls=":", color="grey")
        ax[j].set(xlabel="Dönem", ylabel=["Kayıp", "Doğruluk"][j], title=model)
        ax[j].legend()
    fig.tight_layout()
    fig.savefig(path / "curves.png", dpi=150)
    plt.close(fig)
fig, axes = plt.subplots(4, 2, figsize=(10, 10), sharex=True)
for row, m in enumerate(models):
    h = hist[m]
    for j, ax in enumerate(axes[row]):
        for k, label, color in [(0, "Eğitim", "#165397"), (2, "Doğrulama", "#c45120")]:
            ax.plot(np.arange(len(h)) + 1, h[:, j + k], label=label, color=color)
        ax.axvline(metrics[m]["best_epoch"], ls=":", color="grey")
        ax.set_ylabel(m + " · " + ["Kayıp", "Doğruluk"][j])
        ax.grid(alpha=0.2)
        if row == 0:
            ax.legend()
        if row == 3:
            ax.set_xlabel("Dönem")
fig.tight_layout()
fig.savefig(root / "curves.png", dpi=155)
plt.close(fig)
a, b = correct["Hybrid"], correct["CNN"]
d = a.astype(int) - b.astype(int)
wins, losses = int(sum(d == 1)), int(sum(d == -1))
se = np.sqrt(np.var(d.reshape(20, 500), axis=1, ddof=1).mean() / len(d))
out = dict(
    wins=wins,
    losses=losses,
    both=int(sum(a & b)),
    neither=int(sum(~a & ~b)),
    p=binomtest(wins, wins + losses).pvalue,
    ci_pp=list(100 * (d.mean() + np.array([-1, 1]) * 1.96 * se)),
    delta=dict(zip(names, d.reshape(20, 500).sum(1).tolist())),
)
print(out)
(root / "paired.json").write_text(json.dumps(out, indent=2))
