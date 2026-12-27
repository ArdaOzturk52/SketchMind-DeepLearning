import json, csv
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from config import CLASSES
import torch


def report(folder, history, y, preds, metrics, model, im, x, n):
    result = classification_report(
        y, preds, target_names=CLASSES, output_dict=True, zero_division=0
    )
    print(classification_report(y, preds, target_names=CLASSES, zero_division=0))
    h = np.array(history)
    result.update(
        loss=metrics[0],
        seconds=float(h[:, 4].sum()),
        parameters=sum(p.numel() for p in model.parameters()),
        best_epoch=int(h[:, 2].argmin() + 1),
    )
    np.savetxt(
        folder / "predictions.csv",
        np.column_stack((y, preds)),
        fmt="%d",
        delimiter=",",
        header="true,predicted",
        comments="",
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for j, ax in enumerate(axes):
        ax.plot(np.arange(len(h)) + 1, h[:, j], label="Eğitim")
        ax.plot(np.arange(len(h)) + 1, h[:, j + 2], label="Doğrulama")
        ax.set(xlabel="Dönem", ylabel=["Kayıp", "Doğruluk"][j])
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "curves.png", dpi=160)
    fig, ax = plt.subplots(figsize=(14, 12))
    ConfusionMatrixDisplay.from_predictions(
        y,
        preds,
        display_labels=CLASSES,
        xticks_rotation=90,
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )
    fig.tight_layout()
    fig.savefig(folder / "matrix.png", dpi=160)
    fig, axes = plt.subplots(4, 5, figsize=(13, 10))
    for i, ax in enumerate(axes.flat):
        ids = np.where(y == i)[0]
        b = next((k for k in ids if preds[k] != i), ids[0])
        ax.imshow(im[b, 0], cmap="gray")
        ax.set_title(CLASSES[i] + " → " + CLASSES[preds[b]], fontsize=9)
        ax.axis("off")
    fig.savefig(folder / "examples.png", dpi=140)
    if folder.name == "Hybrid":
        idx = [np.where(y == i)[0][0] for i in (0, 5, 10, 15)]
        d = next(model.parameters()).device
        with torch.no_grad():
            _, w = model(im[idx].float().to(d) / 255, x[idx].to(d), n[idx])
        fig, axes = plt.subplots(4, 2, figsize=(10, 9), width_ratios=(1, 4))
        for i, k in enumerate(idx):
            a, b = axes[i]
            a.imshow(im[k, 0], cmap="gray")
            a.axis("off")
            b.plot(w[i, : n[k]].cpu().numpy())
            for t in np.where(x[k, :, 4].numpy())[0]:
                b.axvline(t, color="grey", alpha=0.35)
            b.set(title=CLASSES[y[k]], xlabel="Nokta sırası", ylabel="Ağırlık")
        fig.tight_layout()
        fig.savefig(folder / "attention.png", dpi=160)
    plt.close("all")
    print(result["macro avg"])
    (folder / "metrics.json").write_text(json.dumps(result, indent=2))
    with (folder.parent / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "parameters",
                "seconds",
            ]
        )
        for path in sorted(folder.parent.glob("*/metrics.json")):
            r = json.loads(path.read_text())
            m = r["macro avg"]
            writer.writerow(
                [
                    path.parent.name,
                    r["accuracy"],
                    m["precision"],
                    m["recall"],
                    m["f1-score"],
                    r["parameters"],
                    r["seconds"],
                ]
            )
