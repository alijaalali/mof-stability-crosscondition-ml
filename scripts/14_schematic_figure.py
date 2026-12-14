import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15.2, 13.6))
ax.set_xlim(-0.4, 15.0)
ax.set_ylim(-0.4, 13.0)
ax.axis("off")

BLUE = "#2b6cb0"
DARKBLUE = "#2c5282"
GRAY = "#4a5568"
GRAY2 = "#718096"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"

PAD = 0.3


def box(xy, w, h, text, fc, ec="black", fontsize=12.5, fontweight="bold",
        textcolor="white", lw=1.8, boxstyle="round,pad=0.3,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.4)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p0, p1, color=GRAY, lw=2.3, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=20,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle,
                         shrinkA=3, shrinkB=3)
    ax.add_patch(a)


# ---- Row 1: three independently released source datasets ----
y1 = 11.2
h1 = 1.4
_, _, w1, hh1, cx1, cy1 = box((0.2, y1), 4.7, h1,
    "Solvent-removal stability\n(Nandy et al. 2022)\n2,179 MOFs, 1,174 sources",
    BLUE, fontsize=12.5)
_, _, w2, hh2, cx2, cy2 = box((5.15, y1), 4.7, h1,
    "Thermal decomposition\n(Nandy et al. 2022)\n3,132 MOFs, 1,885 sources",
    BLUE, fontsize=12.5)
_, _, w3, hh3, cx3, cy3 = box((10.1, y1), 4.7, h1,
    "Water/acid/base/boiling\n(Terrones et al. 2024)\n1,092 MOFs",
    BLUE, fontsize=12.5)

# ---- Row 2: harmonization ----
y2 = 9.35
h2b = 1.25
_, _, w4, h4, cx4, cy4 = box((4.0, y2), 7.0, h2b,
    "Harmonized: 4,968 unique MOFs\n145 shared RAC + Zeo++ descriptors",
    GRAY, fontsize=14)

arrow((cx1, cy1 - h1 / 2 - PAD), (cx4 - 1.3, cy4 + h2b / 2 + PAD), connectionstyle="arc3,rad=0.12")
arrow((cx2, cy2 - h1 / 2 - PAD), (cx4, cy4 + h2b / 2 + PAD))
arrow((cx3, cy3 - h1 / 2 - PAD), (cx4 + 1.3, cy4 + h2b / 2 + PAD), connectionstyle="arc3,rad=-0.12")

# ---- Row 3: two parallel analysis tracks ----
y3 = 7.3
h3b = 1.5
_, _, w5, h5, cx5, cy5 = box((0.4, y3), 6.8, h3b,
    "13 classifier + 14 regressor families\nbenchmarked per task, with a\nsource-level cluster bootstrap",
    GRAY2, fontsize=13)
_, _, w6, h6, cx6, cy6 = box((7.8, y3), 6.8, h3b,
    "Cross-condition transfer test\n+ leave-one-metal-out\nextrapolation",
    GRAY2, fontsize=13)

arrow((cx4 - 1.0, cy4 - h2b / 2 - PAD), (cx5, cy5 + h3b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx4 + 1.0, cy4 - h2b / 2 - PAD), (cx6, cy6 + h3b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Row 4: results of each track ----
y4 = 5.0
h4b = 1.5
_, _, w7, h7, cx7, cy7 = box((0.4, y4), 6.8, h4b,
    "Matches or beats published\nsingle-model baselines; training-set\nsource concentration Gini 0.28–0.35",
    GREEN, fontsize=13)
_, _, w8, h8, cx8, cy8 = box((7.8, y4), 6.8, h4b,
    "Conditions ≈ statistically independent;\nlanthanide vs.\\ transition-metal class\npredicts extrapolation success ($p<0.05$)",
    RED, fontsize=13)

arrow((cx5, cy5 - h3b / 2 - PAD), (cx7, cy7 + h4b / 2 + PAD))
arrow((cx6, cy6 - h3b / 2 - PAD), (cx8, cy8 + h4b / 2 + PAD))

# ---- Converge to central mechanism box ----
y5 = 2.85
h5b = 1.3
_, _, w9, h9, cx9, cy9 = box((3.3, y5), 8.4, h5b,
    "Chemistry (RAC descriptors), not pore geometry,\ndrives both benchmark accuracy and extrapolation failure",
    GOLD, fontsize=13.5)

arrow((cx7, cy7 - h4b / 2 - PAD), (cx9 - 1.4, cy9 + h5b / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx8, cy8 - h4b / 2 - PAD), (cx9 + 1.4, cy9 + h5b / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Bottom row: three corroborating-robustness-check boxes ----
y6 = 0.3
h6b = 1.6
_, _, w10, h10, cx10, cy10 = box((0.2, y6), 4.7, h6b,
    "Multi-task training finds\nno exploitable cross-condition\nsignal to share",
    DARKBLUE, fontsize=12)
_, _, w11, h11, cx11, cy11 = box((5.15, y6), 4.7, h6b,
    "Champion model's own\nuncertainty flags likely errors\nat no extra labeling cost",
    DARKBLUE, fontsize=12)
_, _, w12, h12, cx12, cy12 = box((10.1, y6), 4.7, h6b,
    "Removing influential training\npoints does not fix the error\nceiling; it is feature-driven",
    DARKBLUE, fontsize=12)

arrow((cx9 - 2.2, cy9 - h5b / 2 - PAD), (cx10, cy10 + h6b / 2 + PAD), connectionstyle="arc3,rad=0.12")
arrow((cx9, cy9 - h5b / 2 - PAD), (cx11, cy11 + h6b / 2 + PAD))
arrow((cx9 + 2.2, cy9 - h5b / 2 - PAD), (cx12, cy12 + h6b / 2 + PAD), connectionstyle="arc3,rad=-0.12")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=300, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
