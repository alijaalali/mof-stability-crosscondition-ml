import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
FIGDIR = BASE / "figures"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "font.family": "serif", "pdf.fonttype": 42,
})

COLOR_MODEL = "#4C72B0"
COLOR_BASELINE = "#C44E52"


def load(name):
    with open(PROCESSED / name) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 5 (main): Lorenz curve + Gini coefficient, training-set source
# concentration -- the direct, quantitative visualization of the finding
# that a handful of papers dominate the training data.
# ---------------------------------------------------------------------------

def figure_5_lorenz():
    add = load("additional_analyses_results.json")
    conc = add["source_concentration"]

    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1, label="Perfect equality")
    for task, label, color in [("solvent_removal", "Solvent-removal", COLOR_MODEL),
                                ("thermal_decomposition", "Thermal decomposition", COLOR_BASELINE)]:
        x = conc[task]["lorenz_x"]
        y = conc[task]["lorenz_y"]
        g = conc[task]["gini"]
        ax.plot(x, y, color=color, linewidth=1.8, label=f"{label} (Gini={g:.2f})")
    ax.set_xlabel("Cumulative share of source papers")
    ax.set_ylabel("Cumulative share of training rows")
    ax.set_title("Training-set source-paper concentration")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig5_lorenz_concentration.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6 (main): training-cost vs. performance trade-off, all model
# families, both large-n tasks -- genuinely new information (practical
# compute cost), not shown in any other figure.
# ---------------------------------------------------------------------------

def figure_6_cost_performance():
    p3 = load("baseline_results.json")
    solvent = next(r for r in p3 if r["task"] == "solvent_removal_stability")
    thermal = next(r for r in p3 if r["task"] == "thermal_decomposition_temperature")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))

    offsets = [(3, 3), (3, -8), (3, 7), (3, -4), (-28, 3), (3, 3), (3, -8),
               (3, 7), (3, -4), (-32, -8), (3, 3), (3, -8), (3, 7), (-20, 7)]

    solvent_custom_offsets = {
        "RandomForest": (8, 6), "ExtraTrees": (-46, 4), "XGBoost": (8, -2),
        "Bagging": (8, 10), "HistGradientBoosting": (8, -10), "LightGBM": (-56, -4),
    }
    ax = axes[0]
    for i, (name, m) in enumerate(solvent["models"].items()):
        ax.scatter(m["train_seconds"], m["roc_auc"], color=COLOR_MODEL, s=28, zorder=3)
        off = solvent_custom_offsets.get(name, offsets[i % len(offsets)])
        ax.annotate(name, (m["train_seconds"], m["roc_auc"]), fontsize=5.6,
                    xytext=off, textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Training time (s, log scale)")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("(a) Solvent-removal stability")
    ax.margins(x=0.25, y=0.15)

    thermal_custom_offsets = {
        "RandomForest": (10, -3), "ExtraTrees": (-46, -14), "XGBoost": (10, -11),
        "Bagging": (10, 16), "HistGradientBoosting": (10, 9),
    }
    ax = axes[1]
    for i, (name, m) in enumerate(thermal["models"].items()):
        ax.scatter(m["train_seconds"], m["MAE"], color=COLOR_BASELINE, s=28, zorder=3)
        off = thermal_custom_offsets.get(name, offsets[i % len(offsets)])
        ax.annotate(name, (m["train_seconds"], m["MAE"]), fontsize=5.6,
                    xytext=off, textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Training time (s, log scale)")
    ax.set_ylabel("Test MAE (°C)")
    ax.set_title("(b) Thermal decomposition")
    ax.margins(x=0.25, y=0.15)

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig6_cost_performance.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7 (main): effect-size view of cross-condition correlations --
# complements Figure 3's p-value view with magnitude/direction, which a
# p-value alone cannot convey.
# ---------------------------------------------------------------------------

def figure_7_effect_sizes():
    p5 = load("cross_condition_transfer_results.json")
    corr = p5["label_level_correlation"]

    pairs, effects, kinds = [], [], []
    mapping = [
        ("solvent_vs_thermal", "Solvent-Thermal", "point_biserial_r"),
        ("solvent_vs_water_label", "Solvent-Water", "point_biserial_r"),
        ("solvent_vs_acid_label", "Solvent-Acid", "phi_coefficient"),
        ("solvent_vs_base_label", "Solvent-Base", "phi_coefficient"),
        ("solvent_vs_boiling_label", "Solvent-Boiling", "phi_coefficient"),
        ("thermal_vs_water_label", "Thermal-Water", "spearman_rho"),
        ("thermal_vs_acid_label", "Thermal-Acid", "point_biserial_r"),
        ("thermal_vs_base_label", "Thermal-Base", "point_biserial_r"),
        ("thermal_vs_boiling_label", "Thermal-Boiling", "point_biserial_r"),
    ]
    for key, label, effect_key in mapping:
        pairs.append(label)
        effects.append(corr[key][effect_key])

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    y = np.arange(len(pairs))
    colors = [COLOR_MODEL if e >= 0 else COLOR_BASELINE for e in effects]
    ax.barh(y, effects, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(pairs, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Effect size (point-biserial $r$ / $\\phi$ / Spearman $\\rho$)")
    ax.set_title("Cross-condition correlation, effect size")
    ax.set_xlim(-0.3, 0.3)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig7_effect_sizes.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8 (SI): confusion matrix, water-stability 4-class task.
# ---------------------------------------------------------------------------

def figure_8_confusion():
    add = load("additional_analyses_results.json")
    cm_data = add["water_confusion_matrix"]
    cm = np.array(cm_data["confusion_matrix"])
    labels = cm_data["labels"]
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})", ha="center", va="center",
                    fontsize=7, color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted water-stability class")
    ax.set_ylabel("True water-stability class")
    ax.set_title("RandomForest, test partition")
    fig.colorbar(im, ax=ax, shrink=0.8, label="row-normalized fraction")
    fig.tight_layout()
    fig.savefig(FIGDIR / "figs5_water_confusion_matrix.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 9 (SI): metal-group comparison, lanthanide vs. transition-metal,
# leave-one-metal-out performance.
# ---------------------------------------------------------------------------

def figure_9_metal_groups():
    add = load("additional_analyses_results.json")
    mg = add["metal_group_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4))

    ax = axes[0]
    groups = mg["solvent_removal_stability"]["group_values"]
    data = [groups["lanthanide"], groups["transition_metal"], groups["other"]]
    labels = [f"Lanthanide\n(n={len(groups['lanthanide'])})",
              f"Transition metal\n(n={len(groups['transition_metal'])})",
              f"Other\n(n={len(groups['other'])})"]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(COLOR_MODEL)
        patch.set_alpha(0.6)
    p = mg["solvent_removal_stability"]["mannwhitney_lanthanide_vs_transition_metal"]["p"]
    ax.set_ylabel("Held-out ROC-AUC")
    ax.set_title(f"(a) Solvent-removal (Mann-Whitney $p$={p:.3f})", fontsize=8.5)

    ax = axes[1]
    groups_t = mg["thermal_decomposition_temperature"]["group_values"]
    data_t = [groups_t["lanthanide"], groups_t["transition_metal"], groups_t["other"]]
    labels_t = [f"Lanthanide\n(n={len(groups_t['lanthanide'])})",
                f"Transition metal\n(n={len(groups_t['transition_metal'])})",
                f"Other\n(n={len(groups_t['other'])})"]
    bp = ax.boxplot(data_t, tick_labels=labels_t, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(COLOR_BASELINE)
        patch.set_alpha(0.6)
    p_t = mg["thermal_decomposition_temperature"]["mannwhitney_lanthanide_vs_transition_metal"]["p"]
    ax.set_ylabel("Held-out MAE (°C)")
    ax.set_title(f"(b) Thermal decomposition (Mann-Whitney $p$={p_t:.3f})", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGDIR / "figs6_metal_group_comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure_5_lorenz()
    figure_6_cost_performance()
    figure_7_effect_sizes()
    figure_8_confusion()
    figure_9_metal_groups()
    print("All additional figures written to", FIGDIR)
