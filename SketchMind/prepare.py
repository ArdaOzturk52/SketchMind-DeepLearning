import csv, hashlib, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from config import CLASSES, SEED


def encode(strokes):
    canvas = Image.new("L", (128, 128))
    brush = ImageDraw.Draw(canvas)
    points = []
    for xs, ys in strokes:
        if (
            not xs
            or len(xs) != len(ys)
            or any(type(v) != int or not 0 <= v <= 255 for v in xs + ys)
        ):
            raise ValueError
        xy = [(6 + x * 115 / 255, 6 + y * 115 / 255) for x, y in zip(xs, ys)]
        if len(xy) == 1:
            x, y = xy[0]
            brush.ellipse((x - 2, y - 2, x + 2, y + 2), 255)
        else:
            brush.line(xy, 255, width=5, joint="curve")
        points.extend(
            (x, y, int(i == len(xs) - 1)) for i, (x, y) in enumerate(zip(xs, ys))
        )
    if len(set(p[:2] for p in points)) < 2:
        raise ValueError
    a = np.array(points, dtype="f")
    xy = a[:, :2] / 255
    delta = np.diff(xy, axis=0, prepend=xy[:1])
    return np.array(canvas.resize((32, 32), Image.Resampling.LANCZOS)), np.column_stack(
        (xy, delta, a[:, 2])
    )


mode = sys.argv[1]
size = {"pilot": 20, "full": 5000}[mode]
root = Path(mode)
root.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
ids, pixels = set(), set()
images, seq, rows = [], [], []
stats = Counter()
for c, name in enumerate(CLASSES):
    splits = rng.permutation(
        [0] * (8 * size // 10) + [1] * (size // 10) + [2] * (size // 10)
    )
    i = 0
    with open("raw/" + name + ".ndjson", "rb") as f:
        if mode == "full":
            for _ in range(20):
                next(f)
        for line in f:
            try:
                r = json.loads(line)
                k = str(r["key_id"])
                if not k.isdigit() or r["word"] != name:
                    raise ValueError
                if k in ids:
                    stats["duplicate_id"] += 1
                    continue
                im, s = encode(r["drawing"])
            except (TypeError, ValueError, KeyError):
                stats["invalid"] += 1
                continue
            h = hashlib.sha256(im.tobytes()).hexdigest()
            if h in pixels:
                stats["duplicate_image"] += 1
                continue
            ids.add(k)
            pixels.add(h)
            rows.append((k, name, c, int(splits[i]), len(s), h))
            images.append(im)
            seq.append(s)
            i += 1
            if i == size:
                break
    assert i == size, (name, i)
with (root / "manifest.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["key_id", "class", "label", "split", "length", "pixel_sha256"])
    w.writerows(rows)
y, split, length = np.array([r[2:5] for r in rows]).T
cap = int(np.quantile(length[split == 0], 0.99, method="higher"))
x = np.zeros((len(y), cap, 5), "f")
for i, s in enumerate(seq):
    x[i, : len(s)] = s[:cap]
stats.update(total=len(y), cap=cap, truncated=int(sum(length > cap)))
print(stats)
(root / "stats.json").write_text(json.dumps(stats))
np.savez(
    root / "data.npz",
    image=np.stack(images)[:, None],
    sequence=x,
    length=np.minimum(length, cap),
    label=y,
    split=split,
)
