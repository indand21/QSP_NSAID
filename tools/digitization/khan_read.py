"""Second reading of Khan 2002 Figures 2 and 3: three series with filled circle, triangle and square symbols.

Usage: khan_read.py <image> <x_first> <x_step> <y_zero_row> <units_per_px> <y_top> <result.json> <overlay.png>
For every sampling time the three symbol templates are correlated with the image near the nominal column,
and the three symbols are assigned to distinct rows so that the summed correlation is largest.
"""
import itertools, json, sys
import numpy as np
from PIL import Image, ImageDraw

src, x_first, x_step, zero, scale, y_top, out_json, out_png = sys.argv[1], *map(float, sys.argv[2:7]), sys.argv[7], sys.argv[8]
g = np.asarray(Image.open(src).convert("L")).astype(float)
d = 255. - g
d[d < 60.] = 0.


def template(kind, n):
    t = np.zeros((n + 4, n + 4))
    c = (n + 3) / 2.
    for r in range(n + 4):
        for k in range(n + 4):
            if kind == "square":
                inside = 2 <= r < n + 2 and 2 <= k < n + 2
            elif kind == "circle":
                inside = (r - c) ** 2 + (k - c) ** 2 <= (n / 2.) ** 2
            else:  # triangle, apex up
                inside = 2 <= r < n + 2 and abs(k - c) <= (r - 2 + .5) / n * n / 2.
            t[r, k] = float(inside)
    return t - t.mean()


def curve(t, x, y_low, y_high, reach=4):
    h = t.shape[0] // 2
    norm = np.sqrt((t * t).sum())
    best = {}
    for dx in range(-reach, reach + 1):
        xi = int(round(x)) + dx
        for y in range(max(y_low, h), min(y_high, d.shape[0] - h - 1)):
            p = d[y - h:y + h + 1, xi - h:xi + h + 1]
            if p.shape != t.shape or p.max() <= 0.:
                continue
            p = p - p.mean()
            s = float((p * t).sum() / (np.sqrt((p * p).sum()) * norm + 1e-9))
            if s > best.get(y, (-2., 0))[0]:
                best[y] = (s, dx)
    return best


def maxima(best, floor=.45, keep=5):
    ys = sorted(best)
    peaks = [(best[y][0], y) for y in ys if best[y][0] >= floor and best[y][0] >= best.get(y - 1, (-2,))[0] and best[y][0] >= best.get(y + 1, (-2,))[0]]
    out = []
    for s, y in sorted(peaks, reverse=True):
        if all(abs(y - other) > 5 for _, other in out):
            out.append((s, y))
    return out[:keep]


sizes = {"circle": 15, "triangle": 15, "square": 15}
if len(sys.argv) > 9:
    sizes = dict(zip(sizes, map(int, sys.argv[9:12])))
templates = {k: template(k, n) for k, n in sizes.items()}
big = Image.open(src).convert("RGB")
draw = ImageDraw.Draw(big)
colors = {"circle": (255, 0, 0), "triangle": (0, 160, 0), "square": (0, 0, 255)}
result = {k: [] for k in templates}
for i in range(12):
    x = x_first + i * x_step
    cands = {k: maxima(curve(t, x, int(y_top), int(zero) + 12)) + [(0., None)] for k, t in templates.items()}
    best, pick = -1., None
    for combo in itertools.product(*cands.values()):
        rows = [y for _, y in combo if y is not None]
        if any(abs(a - b) < 9 for a, b in itertools.combinations(rows, 2)):
            continue
        total = sum(s for s, _ in combo)
        if total > best:
            best, pick = total, combo
    for (kind, _), (s, y) in zip(templates.items(), pick):
        result[kind].append(None if y is None else [round((zero - y) * scale, 1), round(s, 2)])
        if y is not None:
            draw.line([(x - 14, y), (x + 14, y)], fill=colors[kind], width=1)
for kind, values in result.items():
    print(kind, sizes[kind], [v[0] if v else None for v in values], "| mean score", round(float(np.mean([v[1] for v in values if v])), 3))
json.dump(result, open(out_json, "w"))
big.save(out_png)
