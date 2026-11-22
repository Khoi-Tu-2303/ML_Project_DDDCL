"""
Pipeline figure: bin balancing by distance + DDCL scoring.

Mirrors the implementation in src/dddcl/curriculum:
  geometry.py   -> class centroids, normalized distance r_hat
  partition.py  -> 1D KDE per class, horizontal density levels -> bins
  (pooling)     -> bins with the same local index are pooled across classes
  resample.py   -> SMOTE inside the smallest bins up to the majority class
  scoring.py    -> DDCL-Density (bins by size) / DDCL-Point (by distance)

Illustration only: synthetic toy numbers, 3 bins (2 density levels).

Usage:  python plot_pipeline_bins.py [out_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from scipy.stats import gamma

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["hatch.linewidth"] = 1.3
plt.rcParams["mathtext.fontset"] = "dejavusans"

# ---------------------------------------------------------------- palette
NAVY = "#1B2A41"
MUTED = "#64748B"
BG = "#EEF1F8"
PINK, TEAL, GOLD = "#F0476E", "#118AB2", "#FFB703"
CLS = [PINK, TEAL, GOLD]
BIN = ["#334155", "#94A3B8", "#E2E8F0"]  # bin 1 (peak) .. bin 3 (tails)
BIN_TXT = ["white", "white", NAVY]
PURPLE = "#6D28D9"
TINT = "#F1F5F9"

W, H = 1840, 1040
PW = 560
COLS = [30, 640, 1250]
ROWS = [(85, 395), (565, 440)]
HEAD = 52

rng = np.random.default_rng(7)

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


# ---------------------------------------------------------------- helpers
def card(col, row, num, title):
    x, (y, h) = COLS[col], ROWS[row]
    ax.add_patch(FancyBboxPatch((x + 3, y + 4), PW, h, boxstyle="round,pad=0,rounding_size=14",
                                fc="#C9D1E3", ec="none", alpha=0.55, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), PW, h, boxstyle="round,pad=0,rounding_size=14",
                                fc="white", ec="none", zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), PW, HEAD, boxstyle="round,pad=0,rounding_size=14",
                                fc=NAVY, ec="none", zorder=3))
    ax.add_patch(Rectangle((x, y + HEAD / 2), PW, HEAD / 2, fc=NAVY, ec="none", zorder=3))
    ax.add_patch(Circle((x + 32, y + HEAD / 2), 14, fc="white", ec="none", zorder=4))
    ax.text(x + 32, y + HEAD / 2 + 0.5, str(num), color=NAVY, fontsize=13, fontweight="bold",
            ha="center", va="center", zorder=5)
    ax.text(x + 58, y + HEAD / 2, title, color="white", fontsize=14, fontweight="bold",
            ha="left", va="center", zorder=5)
    return x, y + HEAD  # body origin


def diamond(cx, cy, r=11, lw=2.6, z=8):
    ax.add_patch(Polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)],
                         closed=True, fc="white", ec=NAVY, lw=lw, zorder=z))


def dot(cx, cy, r, color, z=6, **kw):
    ax.add_patch(Circle((cx, cy), r, fc=color, ec=kw.pop("ec", "white"), lw=kw.pop("lw", 0.8), zorder=z, **kw))


def badge(cx, cy, k, r=11, z=9):
    ax.add_patch(Circle((cx, cy), r, fc=BIN[k], ec=NAVY if k == 2 else "none", lw=0.8, zorder=z))
    ax.text(cx, cy + 0.5, str(k + 1), color=BIN_TXT[k], fontsize=10.5, fontweight="bold",
            ha="center", va="center", zorder=z + 1)


def arrow(pts, lw=2.6):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=NAVY, lw=lw, solid_capstyle="round", zorder=6)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=lw, mutation_scale=24,
                                shrinkA=0, shrinkB=0), zorder=6)
    if len(pts) == 2:
        pass


def hatched_bar(x, y_base, w, h_solid, h_extra, color):
    ax.add_patch(Rectangle((x, y_base - h_solid), w, h_solid, fc=color, ec="white", lw=0.8, zorder=6))
    if h_extra > 0:
        ax.add_patch(Rectangle((x, y_base - h_solid - h_extra), w, h_extra, fc="#ffffff",
                               ec=color, lw=1.6, hatch="////", zorder=6))


def bars(ox, y_base, counts, scale, bw=34, gap=8, alpha=1.0):
    n = len(counts)
    total = n * bw + (n - 1) * gap
    x0 = ox - total / 2
    for i, c in enumerate(counts):
        ax.add_patch(Rectangle((x0 + i * (bw + gap), y_base - c * scale), bw, c * scale,
                               fc=CLS[i], ec="white", lw=0.8, alpha=alpha, zorder=6))


# ---------------------------------------------------------------- title
ax.text(30, 42, "Pipeline DDCL: bin theo khoảng cách  →  cân bằng  →  chấm điểm",
        color=NAVY, fontsize=22, fontweight="bold", ha="left", va="center")

# ---------------------------------------------------------------- 1 clusters
ox, oy = card(0, 0, 1, "Dữ liệu huấn luyện & tâm cụm")
centers = [(150, 105), (410, 90), (275, 225)]
spread = [(44, 34), (46, 36), (50, 30)]
for i, (c, s) in enumerate(zip(centers, spread)):
    pts = rng.normal(c, s, size=(28, 2))
    pts = np.clip(pts, [30, 22], [530, 275])
    mu = pts.mean(axis=0)
    for p in pts[rng.choice(len(pts), 3, replace=False)]:
        ax.plot([ox + p[0], ox + mu[0]], [oy + p[1], oy + mu[1]], color=CLS[i], lw=1.1,
                ls=(0, (3, 3)), alpha=0.55, zorder=5)
    for p in pts:
        dot(ox + p[0], oy + p[1], 6.2, CLS[i])
    diamond(ox + mu[0], oy + mu[1])
ly = oy + 312
for i, lab in enumerate(["Lớp 1", "Lớp 2", "Lớp 3"]):
    dot(ox + 70 + i * 100, ly, 6.5, CLS[i])
    ax.text(ox + 82 + i * 100, ly, lab, fontsize=11, color=NAVY, va="center")
diamond(ox + 400, ly, r=8, lw=2.2)
ax.text(ox + 414, ly, "Tâm cụm", fontsize=11, color=NAVY, va="center")

# ---------------------------------------------------------------- 2 distributions
ox, oy = card(1, 0, 2, "Phân phối khoảng cách từng lớp")
shapes = [(6.0, 0.070), (9.0, 0.060), (5.0, 0.060)]  # (a, scale) per class
xg = np.linspace(0, 1, 400)
pdfs = [gamma.pdf(xg, a, scale=s) for a, s in shapes]
X0, X1, BASE, TOP = 60, 520, 250, 30
hscale = (BASE - TOP) / max(p.max() for p in pdfs)
for i, p in enumerate(pdfs):
    px = ox + X0 + xg * (X1 - X0)
    py = oy + BASE - p * hscale
    ax.fill_between(px, py, oy + BASE, color=CLS[i], alpha=0.22, zorder=4, lw=0)
    ax.plot(px, py, color=CLS[i], lw=3.2, zorder=6, solid_capstyle="round")
    samp = gamma.rvs(shapes[i][0], scale=shapes[i][1], size=24, random_state=100 + i)
    for s in samp[samp < 0.97]:
        dot(ox + X0 + s * (X1 - X0), oy + BASE + 14 + i * 12, 3.4, CLS[i], z=6, lw=0.3)
arrow([(ox + X0 - 10, oy + BASE), (ox + X1 + 20, oy + BASE)], lw=2)
arrow([(ox + X0, oy + BASE + 8), (ox + X0, oy + TOP - 8)], lw=2)
ax.text(ox + X1 + 22, oy + BASE + 16, r"$\hat{r}$", fontsize=15, color=NAVY, va="center")
ax.text(ox + X0 + 8, oy + TOP - 6, "mật độ", fontsize=10.5, color=MUTED, va="center")
ax.text(ox + (X0 + X1) / 2, oy + 322, r"khoảng cách tới tâm cụm  $\hat{r}$", fontsize=11,
        color=MUTED, ha="center", va="center")

# ---------------------------------------------------------------- 3 split into bins
ox, oy = card(2, 0, 3, "Chia bin theo mức mật độ")
LV = [2 / 3, 1 / 3]
for i, (a, s) in enumerate(shapes):
    top = 12 + i * 108
    ch, base = 62, top + 68
    p = gamma.pdf(xg, a, scale=s)
    p = p / p.max()
    px = ox + X0 + xg * (X1 - X0)
    # density bands (bin 1 top, bin 3 bottom)
    edges = [base - ch - 4, base - ch * LV[0], base - ch * LV[1], base]
    for k in range(3):
        ax.add_patch(Rectangle((ox + X0, oy + edges[k]), X1 - X0, edges[k + 1] - edges[k],
                               fc=BIN[k], alpha=[0.16, 0.16, 0.45][k], ec="none", zorder=3))
        badge(ox + X1 + 24, oy + (edges[k] + edges[k + 1]) / 2, k, r=9)
    ax.fill_between(px, oy + base - p * ch, oy + base, color=CLS[i], alpha=0.32, zorder=4, lw=0)
    ax.plot(px, oy + base - p * ch, color=CLS[i], lw=2.8, zorder=6)
    # crossings with the 2 horizontal levels
    peak = int(np.argmax(p))
    cross = []
    for lv in LV:
        l = np.interp(lv, p[: peak + 1], xg[: peak + 1])
        r = np.interp(lv, p[peak:][::-1], xg[peak:][::-1])
        cross.append((l, r))
        ax.plot([ox + X0, ox + X1], [oy + base - ch * lv] * 2, color=NAVY, lw=1.3,
                ls=(0, (2, 3)), zorder=5)
        for xc in (l, r):
            xx = ox + X0 + xc * (X1 - X0)
            ax.plot([xx, xx], [oy + base - ch * lv, oy + base + 18], color=CLS[i], lw=1.2,
                    ls=(0, (2, 2)), alpha=0.8, zorder=5)
            dot(xx, oy + base - ch * lv, 4.6, "white", z=8, ec=CLS[i], lw=1.8)
    # projected bar: tail | mid | center | mid | tail
    b = [0, cross[1][0], cross[0][0], cross[0][1], cross[1][1], 1]
    kind = [2, 1, 0, 1, 2]
    for j in range(5):
        ax.add_patch(Rectangle((ox + X0 + b[j] * (X1 - X0), oy + base + 8),
                               (b[j + 1] - b[j]) * (X1 - X0), 12, fc=BIN[kind[j]], ec="white",
                               lw=1, zorder=6))
    dot(ox + 34, oy + base - 22, 7, CLS[i], z=6)
    ax.plot([ox + X0, ox + X1], [oy + base, oy + base], color=NAVY, lw=1.6, zorder=6)

# ---------------------------------------------------------------- 4 pooled bins
ox, oy = card(0, 1, 4, "Gộp bin giữa các lớp")
counts = [[28, 36, 22], [16, 22, 14], [6, 3, 9]]  # per bin: class 1..3
sc = 210 / 36
bx = [110, 280, 450]
for k in range(3):
    cx = ox + bx[k]
    ax.add_patch(FancyBboxPatch((cx - 75, oy + 62), 150, 245, boxstyle="round,pad=0,rounding_size=10",
                                fc=TINT, ec="#CBD5E1", lw=1.2, zorder=4))
    bars(cx, oy + 295, counts[k], sc)
    for j in range(3):  # three classes flow into the pooled bin
        sx = cx + (j - 1) * 46
        dot(sx, oy + 18, 6, CLS[j])
        ax.plot([sx, cx + (j - 1) * 10], [oy + 25, oy + 59], color=CLS[j], lw=1.6, alpha=0.7, zorder=5)
    badge(cx, oy + 338, k, r=13)

# ---------------------------------------------------------------- 5 oversample
ox, oy = card(1, 1, 5, "Oversample bin ít mẫu nhất")
base = oy + 250
# faded context bins
for k, (cx, cs) in enumerate([(ox + 62, counts[0]), (ox + 160, counts[1])]):
    ax.add_patch(FancyBboxPatch((cx - 42, oy + 55), 84, 205, boxstyle="round,pad=0,rounding_size=8",
                                fc=TINT, ec="#E2E8F0", lw=1, zorder=4, alpha=0.7))
    bars(cx, base, cs, 150 / 36, bw=20, gap=4, alpha=0.35)
    badge(cx, oy + 296, k, r=13)
# highlighted bin: before -> after
ax.add_patch(FancyBboxPatch((ox + 222, oy + 30), 322, 245, boxstyle="round,pad=0,rounding_size=12",
                            fc="none", ec=PURPLE, lw=2.4, ls=(0, (5, 4)), zorder=7))
# (badge 3 sits below the frame, see below)
u = 14.5
bw, gp = 28, 7
for state, cx in enumerate([ox + 292, ox + 472]):
    ax.add_patch(FancyBboxPatch((cx - 62, oy + 58), 124, 200, boxstyle="round,pad=0,rounding_size=8",
                                fc=TINT, ec="#CBD5E1", lw=1, zorder=4))
    total = 3 * bw + 2 * gp
    x0 = cx - total / 2
    cs = counts[2]
    for j in range(3):
        extra = (max(cs) - cs[j]) * u if state == 1 else 0
        hatched_bar(x0 + j * (bw + gp), base, bw, cs[j] * u, extra, CLS[j])
    ax.plot([cx - 56, cx + 56], [base - max(cs) * u] * 2, color=PURPLE, lw=1.6, ls=(0, (4, 3)), zorder=8)
arrow([(ox + 372, oy + 160), (ox + 392, oy + 160)], lw=2.4)
badge(ox + 382, oy + 296, 2, r=13)
# legend + SMOTE interpolation glyph
ly = oy + 345
ax.add_patch(Rectangle((ox + 30, ly - 8), 16, 16, fc=NAVY, ec="none", zorder=6))
ax.text(ox + 54, ly, "gốc", fontsize=10.5, color=NAVY, va="center")
ax.add_patch(Rectangle((ox + 110, ly - 8), 16, 16, fc="white", ec=NAVY, lw=1.4, hatch="////", zorder=6))
ax.text(ox + 134, ly, "thêm", fontsize=10.5, color=NAVY, va="center")
p1, p2, p3 = (ox + 290, ly + 2), (ox + 370, ly - 8), (ox + 450, ly + 3)
ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=PINK, lw=1.2, ls=(0, (2, 3)), alpha=0.7, zorder=5)
for p in (p1, p2, p3):
    dot(*p, 6, PINK)
mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 - 0)
mid2 = ((p2[0] + p3[0]) / 2, (p2[1] + p3[1]) / 2)
for m in (mid, mid2):
    dot(*m, 6, "white", ec=PINK, lw=2)

# ---------------------------------------------------------------- 6 scoring
ox, oy = card(2, 1, 6, "Chấm điểm & sắp xếp")
SQ, GAP, BG_ = 22, 4, 16
x0 = ox + 70


def strip(y, groups):
    x = x0
    spans = []
    for g in groups:
        xs = x
        for c in g:
            ax.add_patch(Rectangle((x, y), SQ, SQ, fc=CLS[c], ec="white", lw=1, zorder=6))
            x += SQ + GAP
        spans.append((xs, x - GAP))
        x += BG_ - GAP
    return spans


def pill(y, text):
    ax.add_patch(FancyBboxPatch((ox + 30, oy + y), 170, 32, boxstyle="round,pad=0,rounding_size=16",
                                fc=NAVY, ec="none", zorder=6))
    ax.text(ox + 115, oy + y + 16.5, text, color="white", fontsize=12, fontweight="bold",
            ha="center", va="center", zorder=7)


sizes = [8, 5, 3]  # samples per bin after oversampling, ordered by size
# DDCL-Density
pill(22, "DDCL-Density")
groups = [list(rng.choice(3, n)) for n in sizes]
spans = strip(oy + 85, groups)
for k, (a, b) in enumerate(spans):
    ax.add_patch(Rectangle((a, oy + 85 + SQ + 8), b - a, 8, fc=BIN[k], ec=NAVY if k == 2 else "none",
                           lw=0.6, zorder=6))
    badge((a + b) / 2, oy + 85 + SQ + 34, k, r=10)
ax.text(ox + 46, oy + 85 + SQ / 2, "", fontsize=1)
# DDCL-Point
pill(190, "DDCL-Point")
n_pt = sum(sizes)
y_pt = oy + 253
xs = x0
for c in rng.choice(3, n_pt):
    ax.add_patch(Rectangle((xs, y_pt), SQ, SQ, fc=CLS[c], ec="white", lw=1, zorder=6))
    xs += SQ + GAP
x_end = xs - GAP
grad = np.linspace(0, 1, 120)
gcol = np.array([[0x33, 0x41, 0x55], [0xE2, 0xE8, 0xF0]]) / 255
for i in range(len(grad) - 1):
    c = gcol[0] * (1 - grad[i]) + gcol[1] * grad[i]
    ax.add_patch(Rectangle((x0 + (x_end - x0) * i / 119, y_pt + SQ + 8), (x_end - x0) / 119 + 0.6, 8,
                           fc=c, ec="none", zorder=6))
diamond(x0 - 22, y_pt + SQ + 12, r=9, lw=2.2)
# shared easy -> hard axis
ya = oy + 345
arrow([(x0, ya), (x_end + 8, ya)], lw=2.4)
ax.text(x0 - 10, ya, "dễ", fontsize=11, color=NAVY, ha="right", va="center", fontweight="bold")
ax.text(x_end + 20, ya, "khó", fontsize=11, color=NAVY, ha="left", va="center", fontweight="bold")

# ---------------------------------------------------------------- inter-panel arrows
mid_y = [ROWS[0][0] + ROWS[0][1] / 2, ROWS[1][0] + ROWS[1][1] / 2]
for r, cs in ((0, (0, 1)), (0, (1, 2)), (1, (0, 1)), (1, (1, 2))):
    xa = COLS[cs[0]] + PW + 6
    xb = COLS[cs[1]] - 6
    arrow([(xa, mid_y[r]), (xb, mid_y[r])])
yb = ROWS[0][0] + ROWS[0][1]
arrow([(COLS[2] + PW / 2, yb + 6), (COLS[2] + PW / 2, yb + 42), (COLS[0] + PW / 2, yb + 42),
       (COLS[0] + PW / 2, ROWS[1][0] - 6)])

# ---------------------------------------------------------------- save
out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "Dynamic_DDCL_Reproduction" / "figures"
out_dir.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(out_dir / f"fig_pipeline_bin_balance.{ext}", dpi=200, facecolor=BG)
print("saved to", out_dir)
