import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(16.0, 15.0))
ax.set_xlim(-0.4, 16.0)
ax.set_ylim(-0.4, 15.8)
ax.axis("off")

BLUE = "#2b6cb0"
DARKBLUE = "#2c5282"
GRAY = "#4a5568"
GRAY2 = "#718096"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"
ARROW_COLOR = "#1a202c"

# Box pad inflation (boxstyle "pad=0.25") adds 0.25 of visible margin on every
# side of a box beyond its nominal (x, y, w, h) rectangle. Two side-by-side
# boxes therefore need a NOMINAL x-gap of at least 2*0.25 = 0.5 before any
# visible gap exists between their rendered edges; 0.9 (3-across rows) and
# 1.1 (2-across rows) below leave a comfortable ~0.4-0.6 visible gap.


def box(xy, w, h, text, fc, ec="black", fontsize=16, fontweight="bold",
        textcolor="white", lw=2.2, boxstyle="round,pad=0.25,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.5)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p0, p1, color=ARROW_COLOR, lw=3.2, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=26,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle,
                         shrinkA=2, shrinkB=2)
    ax.add_patch(a)


# ---- Row 1: three independently released source datasets ----
y1 = 13.9
h1 = 1.5
W3, G3 = 4.5, 0.9
_, _, w1, hh1, cx1, cy1 = box((0.3, y1), W3, h1,
    "Solvent-removal stability\n(Nandy et al. 2022)\n2,179 MOFs, 1,174 sources",
    BLUE, fontsize=15)
_, _, w2, hh2, cx2, cy2 = box((0.3 + W3 + G3, y1), W3, h1,
    "Thermal decomposition\n(Nandy et al. 2022)\n3,132 MOFs, 1,885 sources",
    BLUE, fontsize=15)
_, _, w3, hh3, cx3, cy3 = box((0.3 + 2 * (W3 + G3), y1), W3, h1,
    "Water/acid/base/boiling\n(Terrones et al. 2024)\n1,092 MOFs",
    BLUE, fontsize=15)

# ---- Row 2: harmonization ----
y2 = 11.55
h2b = 1.35
_, _, w4, h4, cx4, cy4 = box((4.2, y2), 7.6, h2b,
    "Harmonized: 4,968 unique MOFs\n145 shared RAC + Zeo++ descriptors",
    GRAY, fontsize=17)

arrow((cx1, cy1 - h1 / 2), (cx4 - 1.6, cy4 + h2b / 2), connectionstyle="arc3,rad=0.15")
arrow((cx2, cy2 - h1 / 2), (cx4, cy4 + h2b / 2))
arrow((cx3, cy3 - h1 / 2), (cx4 + 1.6, cy4 + h2b / 2), connectionstyle="arc3,rad=-0.15")

# ---- Row 3: two parallel analysis tracks ----
y3 = 9.2
h3b = 1.6
W2, G2 = 7.15, 1.1
_, _, w5, h5, cx5, cy5 = box((0.3, y3), W2, h3b,
    "13 classifier + 14 regressor families\nbenchmarked per task, with a\nsource-level cluster bootstrap",
    GRAY2, fontsize=15)
_, _, w6, h6, cx6, cy6 = box((0.3 + W2 + G2, y3), W2, h3b,
    "Cross-condition transfer test\n+ leave-one-metal-out\nextrapolation",
    GRAY2, fontsize=15)

arrow((cx4 - 1.0, cy4 - h2b / 2), (cx5, cy5 + h3b / 2), connectionstyle="arc3,rad=0.1")
arrow((cx4 + 1.0, cy4 - h2b / 2), (cx6, cy6 + h3b / 2), connectionstyle="arc3,rad=-0.1")

# ---- Row 4: results of each track ----
y4 = 6.85
h4b = 1.6
_, _, w7, h7, cx7, cy7 = box((0.3, y4), W2, h4b,
    "Matches or beats published\nsingle-model baselines; training-set\nsource concentration Gini 0.28–0.35",
    GREEN, fontsize=14)
_, _, w8, h8, cx8, cy8 = box((0.3 + W2 + G2, y4), W2, h4b,
    "Conditions ≈ statistically independent;\nlanthanide vs.\\ transition-metal class\npredicts extrapolation success ($p<0.05$)",
    RED, fontsize=14)

arrow((cx5, cy5 - h3b / 2), (cx7, cy7 + h4b / 2))
arrow((cx6, cy6 - h3b / 2), (cx8, cy8 + h4b / 2))

# ---- Converge to central mechanism box ----
y5 = 4.55
h5b = 1.45
_, _, w9, h9, cx9, cy9 = box((3.0, y5), 10.0, h5b,
    "Chemistry (RAC descriptors), not pore geometry,\ndrives both benchmark accuracy and extrapolation failure",
    GOLD, fontsize=16)

arrow((cx7, cy7 - h4b / 2), (cx9 - 1.8, cy9 + h5b / 2), connectionstyle="arc3,rad=0.1")
arrow((cx8, cy8 - h4b / 2), (cx9 + 1.8, cy9 + h5b / 2), connectionstyle="arc3,rad=-0.1")

# ---- Bottom row: three corroborating-robustness-check boxes ----
y6 = 0.3
h6b = 1.9
_, _, w10, h10, cx10, cy10 = box((0.3, y6), W3, h6b,
    "Multi-task training finds\nno exploitable cross-condition\nsignal to share",
    DARKBLUE, fontsize=13.5)
_, _, w11, h11, cx11, cy11 = box((0.3 + W3 + G3, y6), W3, h6b,
    "Champion model's own\nuncertainty flags likely errors\nat no extra labeling cost",
    DARKBLUE, fontsize=13.5)
_, _, w12, h12, cx12, cy12 = box((0.3 + 2 * (W3 + G3), y6), W3, h6b,
    "Removing influential training\npoints does not fix the error\nceiling; it is feature-driven",
    DARKBLUE, fontsize=13.5)

arrow((cx9 - 2.6, cy9 - h5b / 2), (cx10, cy10 + h6b / 2), connectionstyle="arc3,rad=0.15")
arrow((cx9, cy9 - h5b / 2), (cx11, cy11 + h6b / 2))
arrow((cx9 + 2.6, cy9 - h5b / 2), (cx12, cy12 + h6b / 2), connectionstyle="arc3,rad=-0.15")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=220, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
