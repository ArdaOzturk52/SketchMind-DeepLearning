import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from config import SEED, BATCH, PATIENCE, LR, EPOCHS
from cnn import CNN
from lstm import LSTM
from gru import GRU
from hybrid_attention import Hybrid

root = Path(sys.argv[1])
pilot = root.name == "pilot"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(
    device, torch.__version__, torch.cuda.get_device_name() if device == "cuda" else ""
)
data = np.load(root / "data.npz")
im, x, n, y, split = [
    torch.from_numpy(data[k]) for k in ("image", "sequence", "length", "label", "split")
]
signature = hashlib.sha256((root / "manifest.csv").read_bytes()).hexdigest()
for s in range(3):
    assert (
        torch.bincount(y[split == s], minlength=20)
        .eq(([16, 2, 2] if pilot else [4000, 500, 500])[s])
        .all()
    )
print(im.shape, x.shape)
loss_fn = nn.CrossEntropyLoss()
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def epoch(s, step):
    train = s == 0
    model.train(train)
    idx = torch.where(split == s)[0]
    if train:
        idx = idx[
            torch.randperm(
                len(idx), generator=torch.Generator().manual_seed(SEED + step)
            )
        ]
    total = correct = 0
    preds = []
    with torch.set_grad_enabled(train):
        for b in idx.split(BATCH):
            target = y[b].to(device)
            logits, w = model(im[b].to(device).float() / 255, x[b].to(device), n[b])
            assert logits.shape == (len(b), 20)
            if pilot and w is not None:
                assert torch.allclose(w.sum(1), torch.ones_like(w[:, 0]))
                assert not w.cpu()[torch.arange(w.size(1))[None] >= n[b, None]].any()
            loss = loss_fn(logits, target)
            assert torch.isfinite(loss)
            if train:
                opt.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(
                    model.parameters(), 5, error_if_nonfinite=True
                )
                if pilot:
                    assert norm > 0 and all(
                        p.grad is not None for p in model.parameters()
                    )
                opt.step()
            pred = logits.argmax(1)
            total += loss.item() * len(b)
            correct += (pred == target).sum().item()
            preds.extend(pred.tolist())
    return [total / len(idx), correct / len(idx)], preds


for cls in (CNN, LSTM, GRU, Hybrid):
    torch.manual_seed(SEED)
    model = cls().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    folder = root / cls.__name__
    folder.mkdir(exist_ok=True)
    last = folder / "last.pt"
    best = folder / "best.pt"
    history = []
    best_loss = float("inf")
    stale = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        assert state["signature"] == signature
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history, best_loss, stale = state["history"], state["best_loss"], state["stale"]
    print(cls.__name__, sum(p.numel() for p in model.parameters()))
    for step in range(len(history), 1 if pilot else EPOCHS):
        if stale >= PATIENCE:
            break
        torch.manual_seed(SEED + step)
        start = time.monotonic()
        tr, _ = epoch(0, step)
        val, _ = epoch(1, step)
        history.append(tr + val + [time.monotonic() - start])
        print(step + 1, history[-1], flush=True)
        if val[0] < best_loss:
            best_loss = val[0]
            stale = 0
            torch.save(model.state_dict(), folder / "best.tmp")
            (folder / "best.tmp").replace(best)
        else:
            stale += 1
        torch.save(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                history=history,
                best_loss=best_loss,
                stale=stale,
                signature=signature,
            ),
            folder / "last.tmp",
        )
        (folder / "last.tmp").replace(last)
    (folder / "history.json").write_text(json.dumps(history))
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    if pilot:
        assert abs(epoch(1, 0)[0][0] - best_loss) < 1e-5
        print("Pilot OK")
    elif not (folder / "metrics.json").exists():
        from evaluate import report

        metrics, preds = epoch(2, 0)
        report(
            folder,
            history,
            y[split == 2].numpy(),
            preds,
            metrics,
            model,
            im[split == 2],
            x[split == 2],
            n[split == 2],
        )
