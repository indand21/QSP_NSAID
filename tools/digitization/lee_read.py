"""Second reading of Lee 2007 Figure 2A by colour segmentation of the four series."""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
src, out_json, out_png = sys.argv[1:4]
img = Image.open(src).convert("RGB")
im = np.asarray(img).astype(float)[:330]
g = im.mean(axis=2)
AX, AY = 98, 294
def centres(v, off):
    out, i = [], 0
    while i < len(v):
        if v[i] > 0:
            j = i
            while j + 1 < len(v) and v[j + 1] > 0: j += 1
            w = v[i:j + 1]; out.append(round(off + float((np.arange(i, j + 1) * w).sum() / w.sum()), 2)); i = j + 1
        else: i += 1
    return out
dk = np.where(g < 235, 255 - g, 0)
yt = [y for y in centres(dk[:AY - 3, AX - 4], 0) if y in (13.0, 82.5, 153.16, 222.72)]
ys, yi = np.polyfit(yt, [2000, 1500, 1000, 500], 1)
magenta = np.sqrt(((im - np.array((185, 30, 120))) ** 2).sum(axis=2)) < 70
xt = centres(magenta[:AY + 8, AX + 3:520].sum(axis=0).astype(float) * (magenta[:AY + 8, AX + 3:520].sum(axis=0) >= 4), AX + 3)
print("y ticks", yt, "| pg/mL per px", round(-ys, 3), "zero row", round(-yi / ys, 2), "| ketorolac symbol columns", xt, "spacing", np.round(np.diff(xt), 1))
if len(xt) == 9:
    xs, xi = np.polyfit(xt, range(20, 181, 20), 1)
    colours = {"placebo": (27, 42, 120), "paracetamol_1000mg": (27, 170, 170), "rofecoxib_50mg": (228, 160, 60), "ketorolac_30mg": (185, 30, 120)}
    big = img.crop((0, 0, 627, 330)).resize((627 * 3, 330 * 3), Image.LANCZOS); draw = ImageDraw.Draw(big)
    res = {}
    for name, ref in colours.items():
        dist = np.sqrt(((im - np.array(ref)) ** 2).sum(axis=2))
        mask = dist < float(sys.argv[5])
        vals = []
        for t in range(20, 181, 20):
            x = (t - xi) / xs; xl = int(round(x))
            win = mask[:AY + 8, xl - 6:xl + 7]
            rows_, cols_ = np.nonzero(win)
            if len(rows_) < 12:
                vals.append(None); continue
            # keep the densest 13-row block: the symbol, not stray error-bar pixels
            counts = np.bincount(rows_, minlength=win.shape[0])
            block = np.convolve(counts, np.ones(13), mode="same"); c0 = int(block.argmax())
            keep = np.abs(rows_ - c0) <= 7
            y = float(rows_[keep].mean()); n = int(keep.sum())
            vals.append((round(float(ys * y + yi)), n))
            draw.line([(3 * x - 9, 3 * y + 1), (3 * x + 9, 3 * y + 1)], fill=(255, 0, 0), width=1)
        res[name] = vals
        print(name, vals)
    json.dump(res, open(out_json, "w"), indent=1); big.save(out_png)
