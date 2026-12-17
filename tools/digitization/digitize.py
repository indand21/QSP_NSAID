"""Second reading of published figures by image analysis.

Axes are calibrated by regression through the tick marks found in the image. Each plotted point is
located as the darkness-weighted centre of the symbol and its symmetric error bar in the pixel
column of its nominal sampling time. Usage: digitize.py ticks|read <image> <config.json> [overlay.png]
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw


def darkness(path, floor=60.):
    g = np.asarray(Image.open(path).convert("L")).astype(float)
    d = 255. - g
    d[d < floor] = 0.
    return d


def peaks(profile, offset, floor):
    """Centres of the runs of a 1-D profile above a floor, weighted by the profile."""
    out, i = [], 0
    while i < len(profile):
        if profile[i] > floor:
            j = i
            while j + 1 < len(profile) and profile[j + 1] > floor:
                j += 1
            w = profile[i:j + 1]
            out.append((offset + float(np.sum(np.arange(i, j + 1) * w) / w.sum()), float(w.sum())))
            i = j + 1
        else:
            i += 1
    return out


def find_ticks(d, panel):
    """Tick candidates left of the y axis and below the x axis of one panel."""
    x0, x1, y0, y1 = panel["box"]
    ax, ay, n = panel["y_axis_col"], panel["x_axis_row"], panel.get("tick_reach", 3)
    left = d[y0:y1, ax - n:ax - n + 1].sum(axis=1)
    below = d[ay + n:ay + n + 1, x0:x1].sum(axis=0)
    return peaks(left, y0, 40.), peaks(below, x0, 40.)


def line(pixels, values):
    slope, intercept = np.polyfit(pixels, values, 1)
    residual = np.asarray(values) - (slope * np.asarray(pixels) + intercept)
    return float(slope), float(intercept), float(np.abs(residual).max())


def centre(d, x, y_low, y_high, half_width, gap, skip_rows=()):
    """Centre of the heaviest connected vertical structure in the column band around x."""
    xi = int(round(x))
    band = d[y_low:y_high, xi - half_width:xi + half_width + 1].sum(axis=1)
    for row in skip_rows:
        if y_low <= row < y_high:
            band[row - y_low] = 0.
    rows = np.flatnonzero(band > 120.)
    if not len(rows):
        return None
    groups, start = [], rows[0]
    for a, b in zip(rows[:-1], rows[1:]):
        if b - a > gap:
            groups.append((start, a))
            start = b
    groups.append((start, rows[-1]))
    best = max(groups, key=lambda g: band[g[0]:g[1] + 1].sum())
    seg = band[best[0]:best[1] + 1]
    # Symbol and error bar are symmetric about the plotted mean: use the mid-extent, half-pixel edges by weight.
    top = best[0] + (1. - min(seg[0] / seg.max(), 1.)) * .5
    bottom = best[1] - (1. - min(seg[-1] / seg.max(), 1.)) * .5
    weighted = float(np.sum(np.arange(best[0], best[1] + 1) * seg) / seg.sum())
    return y_low + (top + bottom) / 2., y_low + weighted, int(best[1] - best[0] + 1)


def template(kind, size):
    """Synthetic symbol outline on a white margin: 1 is ink, 0 is paper. Size is width or (width, height)."""
    w, h = (size, size) if np.isscalar(size) else size
    t = np.zeros((h + 2, w + 2))
    if kind == "open_square":
        t[1:-1, 1:-1] = 1.
        t[2:-2, 2:-2] = 0.
    elif kind == "filled_square":
        t[1:-1, 1:-1] = 1.
    elif kind == "open_triangle":
        mid = (w + 1) / 2.
        for r in range(1, h + 1):
            half = (r - 1) / (h - 1) * (w - 1) / 2.
            for c in range(w + 2):
                off = abs(c - mid)
                if off <= half + .5 and (r == h or abs(off - half) <= .75):
                    t[r, c] = 1.
    else:
        raise ValueError(kind)
    return t


def match(d, x, y_low, y_high, kind, size, reach=1):
    """Sub-pixel row of the best normalised correlation with the symbol template near column x."""
    t = template(kind, size)
    t = t - t.mean()
    h, hw = t.shape[0] // 2, t.shape[1] // 2
    best = (-2., None, None)
    scores = {}
    for dx in range(-reach, reach + 1):
        xi = int(round(x)) + dx
        for y in range(y_low + h, y_high - h):
            patch = d[y - h:y + h + 1, xi - hw:xi + hw + 1]
            if patch.shape != t.shape or patch.max() <= 0.:
                continue
            p = patch - patch.mean()
            score = float((p * t).sum() / (np.sqrt((p * p).sum() * (t * t).sum()) + 1e-9))
            scores[dx, y] = score
            if score > best[0]:
                best = (score, y, dx)
    score, y, dx = best
    if y is None:
        return None
    a, b, c = scores.get((dx, y - 1), score), score, scores.get((dx, y + 1), score)
    shift = 0. if a + c - 2 * b == 0 else .5 * (a - c) / (a - 2 * b + c)
    return y + float(np.clip(shift, -.5, .5)), score


def main():
    mode, image, config = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3], encoding="utf8"))
    d = darkness(image, 60. if mode == "ticks" else float(next(iter(config.values())).get("floor", 105.)))
    for panel in config.values():
        for x0, x1, y0, y1 in panel.get("ignore", []):
            d[y0:y1, x0:x1] = 0.
    overlay = Image.open(image).convert("RGB")
    overlay = overlay.resize((overlay.width * 4, overlay.height * 4), Image.LANCZOS)
    draw = ImageDraw.Draw(overlay)
    result = {}
    for name, panel in config.items():
        if mode == "ticks":
            ys, xs = find_ticks(d, panel)
            print(name, "y ticks (row, weight):", [(round(p, 1), round(w)) for p, w in ys])
            print(name, "x ticks (col, weight):", [(round(p, 1), round(w)) for p, w in xs])
            continue
        ysl, yin, yres = line(panel["y_tick_rows"], panel["y_tick_values"])
        tx = dict(zip(panel["x_tick_values"], panel["x_tick_cols"]))
        xsl, xin, xres = line(panel["x_linear_cols"], panel["x_linear_values"])
        column = lambda t: tx[t] if t in panel.get("x_direct", []) else (t - xin) / xsl
        rows = []
        for t in panel["times"]:
            x = column(t)
            hit = match(d, x, panel["box"][2], panel["x_axis_row"] - panel.get("clear", 2), panel["symbol"], panel["size"])
            if hit is None:
                rows.append((t, None, None))
                continue
            mid, score = hit
            rows.append((t, round(float(ysl * mid + yin), 4), round(score, 2)))
            draw.line([(4 * x + 2 - 10, 4 * mid + 2), (4 * x + 2 + 10, 4 * mid + 2)], fill=(255, 0, 0), width=1)
        result[name] = dict(units_per_pixel=abs(ysl), y_calibration_max_residual=yres, x_calibration_max_residual=xres, points=rows)
        print(name, f"| {abs(ysl):.5f} units/px | tick residual {yres:.4f}")
        for r in rows:
            print("   ", r)
    if mode == "read":
        if len(sys.argv) > 4:
            overlay.save(sys.argv[4])
        if len(sys.argv) > 5:
            json.dump(result, open(sys.argv[5], "w", encoding="utf8"), indent=1)


main()
