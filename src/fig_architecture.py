"""Architecture figure: one document, four views, one meta-learner. Writes figures/fig_architecture.{png,pdf}."""
import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.bbox": "tight", "pdf.fonttype": 42})
INK, SUB, GRID = "#1a1a19", "#4a4a46", "#b9b9b2"
ACC = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]; TINT = ["#eaf2fb", "#fdf0ea", "#e8f7f1", "#fdf6e3"]
W, H = 6.64, 3.05
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def card(x, y, w, h, fc="#fff", ec=GRID, lw=1.0, r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw, ec=ec, fc=fc, zorder=2))


def arrow(x1, y1, x2, y2, rad=0.0, color="#9a9a94"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, connectionstyle=f"arc3,rad={rad}",
                                 lw=1.1, color=color, shrinkA=1, shrinkB=1, zorder=1))


dx, dy, dw, dh = 0.16, 1.15, 0.80, 0.95
card(dx, dy, dw, dh, ec=SUB, lw=1.2, r=0.05)
ax.add_patch(Rectangle((dx + dw - 0.18, dy + dh - 0.18), 0.18, 0.18, fc="#eeeeea", ec=SUB, lw=0.9, zorder=3))
for i, ly in enumerate(np.linspace(dy + dh - 0.34, dy + 0.14, 6)):
    ax.plot([dx + 0.13, dx + dw - 0.13 - (0.18 if i % 3 == 1 else 0)], [ly, ly], color=GRID, lw=1.4, solid_capstyle="round", zorder=3)
ax.text(dx + dw / 2, dy - 0.12, "News article", ha="center", va="top", fontsize=9, weight="bold", color=INK)
ax.text(dx + dw / 2, dy - 0.32, "text only", ha="center", va="top", fontsize=7.5, color=INK)
views = [("Character view", "How is it written?", "char n-grams → logistic regression"),
         ("Stylometric view", "How does it sound?", "25 style features → boosted trees"),
         ("Log-odds view", "Which words does it choose?", "supervised weights → linear SVM"),
         ("Generative view", "Whose profile does it match?", "TF-IDF → complement naive Bayes")]
vx, vw, vh, gap = 1.52, 2.55, 0.56, 0.12; top0 = 2.78
ax.text(vx + vw / 2 + 0.25, H - 0.09, "one document, four independent readings", ha="center", va="top", fontsize=8, style="italic", color=SUB)
ax.text(5.57, H - 0.09, "one learned judge", ha="center", va="top", fontsize=8, style="italic", color=SUB)
jx, jy, jw, jh = 5.02, 1.10, 1.10, 1.05
for i, ((title, q, tech), ac, tint) in enumerate(zip(views, ACC, TINT)):
    y = top0 - i * (vh + gap) - vh; cy = y + vh / 2
    card(vx, y, vw, vh, fc=tint, ec=GRID, lw=0.9)
    ax.add_patch(Rectangle((vx, y), 0.07, vh, fc=ac, ec="none", zorder=3))
    ax.text(vx + 0.15, y + vh - 0.06, title, fontsize=8, weight="bold", color=INK, va="top")
    ax.text(vx + 0.15, y + vh - 0.25, f"“{q}”", fontsize=7.4, style="italic", weight="bold", color=ac, va="top")
    ax.text(vx + 0.15, y + 0.05, tech, fontsize=6.9, color=INK, va="bottom")
    cx, cw, ch = vx + vw + 0.12, 0.32, 0.26
    card(cx, cy - ch / 2, cw, ch, ec=ac, lw=1.2, r=0.05)
    ax.text(cx + cw / 2, cy, f"$p_{i + 1}$", ha="center", va="center", fontsize=9, color=INK)
    arrow(dx + dw + 0.03, dy + dh / 2, vx - 0.03, cy, rad=-0.12 if cy > dy + dh / 2 else 0.12)
    arrow(cx + cw + 0.03, cy, jx - 0.03, jy + jh / 2 + (cy - (jy + jh / 2)) * 0.25, rad=-0.10 if cy > jy + jh / 2 else 0.10)
card(jx, jy, jw, jh, fc="#f2f2ee", ec=SUB, lw=1.2)
ax.text(jx + jw / 2, jy + jh - 0.11, "Meta-learner", ha="center", va="top", fontsize=8.5, weight="bold", color=INK)
ax.text(jx + jw / 2, jy + jh / 2 + 0.02, "logistic regression\non $p_1$ … $p_4$", ha="center", va="center", fontsize=7.5, color=INK)
ax.text(jx + jw / 2, jy + 0.1, "fitted per corpus", ha="center", va="bottom", fontsize=7.2, style="italic", color=SUB)
ox, ow, oh = 6.22, 0.36, 0.52; oy = jy + jh / 2 - oh / 2
arrow(jx + jw + 0.03, jy + jh / 2, ox - 0.03, jy + jh / 2)
card(ox, oy, ow, oh, ec=INK, lw=1.2, r=0.05)
ax.text(ox + ow / 2, oy + oh * 0.73, "FAKE", ha="center", va="center", fontsize=8, weight="bold", color="#e34948")
ax.text(ox + ow / 2, oy + oh * 0.27, "REAL", ha="center", va="center", fontsize=8, weight="bold", color="#008300")
ax.plot([ox + 0.06, ox + ow - 0.06], [oy + oh / 2] * 2, color=GRID, lw=0.9)
ax.text(vx + vw / 2 + 0.25, 0.06, "training: each view predicts its own training documents out-of-fold (K = 3); the meta-learner is fitted on those predictions only",
        ha="center", va="bottom", fontsize=6.6, color=SUB)
fig.savefig(os.path.join(OUT, "fig_architecture.png"), dpi=600); fig.savefig(os.path.join(OUT, "fig_architecture.pdf")); print("saved")
