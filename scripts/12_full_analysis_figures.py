import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
PROCESSED = BASE / "data" / "processed"
FIGDIR = BASE / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

with open(PROCESSED / "full_analysis_suite_results.json") as f:
    R = json.load(f)

TASKS = [("solvent_removal_stability", "Solvent-removal stability"),
         ("thermal_decomposition_temperature", "Thermal decomposition")]

plt.rcParams.update({"font.size": 9})


def savefig(fig, name):
    fig.savefig(FIGDIR / name, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", name)


fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for ax, (task, label) in zip(axes, TASKS):
    s = R["sensitivity"][task]
    feats = s["top_features"]
    s1 = [s["sobol"][f]["S1"] for f in feats]
    s1c = [s["sobol"][f]["S1_conf"] for f in feats]
    st = [s["sobol"][f]["ST"] for f in feats]
    stc = [s["sobol"][f]["ST_conf"] for f in feats]
    y = np.arange(len(feats))
    ax.barh(y + 0.18, s1, height=0.32, xerr=s1c, label="$S_1$", color="#4472C4", capsize=2)
    ax.barh(y - 0.18, st, height=0.32, xerr=stc, label="$S_T$", color="#ED7D31", capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(feats, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Sobol index")
    ax.set_title(label, fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
fig.suptitle("Saltelli-sampled Sobol sensitivity, top 8 features, RandomForest champion model", y=1.04, fontsize=9)
fig.tight_layout()
savefig(fig, "fig8_sensitivity_sobol.pdf")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
groups = ["geometric_only", "RAC_only", "combined"]
glabels = ["Geometric\nonly", "RAC\nonly", "Combined"]
for ax, (task, label) in zip(axes, TASKS):
    ab = R["ablation"][task]["ablation"]
    if task == "solvent_removal_stability":
        vals = [ab[g]["roc_auc"] for g in groups]
        ax.set_ylabel("ROC-AUC")
    else:
        vals = [ab[g]["MAE"] for g in groups]
        ax.set_ylabel("MAE ($^\\circ$C)")
    bars = ax.bar(glabels, vals, color=["#A5A5A5", "#4472C4", "#2E7D32"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if task.startswith("solvent") else f"{v:.1f}",
                ha="center", va="bottom", fontsize=7)
    ax.set_title(label, fontsize=9)
fig.suptitle("Feature-group ablation: geometric-only vs.\\ RAC-only vs.\\ combined", y=1.04, fontsize=9)
fig.tight_layout()
savefig(fig, "fig9_ablation.pdf")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
for ax, (task, label) in zip(axes, TASKS):
    calib = R["uq"][task]["calibration_by_decile"]
    u = [c["mean_uncertainty"] for c in calib]
    e = [c["mean_abs_error"] for c in calib]
    ax.plot(range(1, len(u) + 1), e, "o-", color="#4472C4")
    ax.axhline(e[0], ls=":", color="gray", lw=1)
    ax.set_xlabel("Uncertainty decile (low $\\to$ high)")
    ax.set_ylabel("Mean |error|" + (" (prob.)" if task.startswith("solvent") else " ($^\\circ$C)"))
    rho = R["uq"][task]["spearman_uncertainty_vs_error"]
    ax.set_title(f"{label} ($\\rho$={rho:.2f})", fontsize=9)
fig.suptitle("RandomForest tree-spread (epistemic) uncertainty calibration, decile-binned", y=1.04, fontsize=9)
fig.tight_layout()
savefig(fig, "fig10_uq_calibration.pdf")

fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
for row, (task, label) in enumerate(TASKS):
    pdp = R["pdp"][task]
    for col, feat in enumerate(pdp["top_features"]):
        ax = axes[row, col]
        g = pdp["pdp"][feat]["grid"]
        a = pdp["pdp"][feat]["average"]
        ax.plot(g, a, color="#4472C4")
        ax.set_xlabel(feat, fontsize=7)
        if col == 0:
            ax.set_ylabel("Predicted\n" + ("P(stable)" if task.startswith("solvent") else "$T_{decomp}$ ($^\\circ$C)"), fontsize=7)
    axes[row, 1].annotate(label, xy=(0.5, 1.12), xycoords="axes fraction",
                           ha="center", fontsize=9, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.95])
savefig(fig, "figs13_pdp.pdf")

fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.5))
for row, (task, label) in enumerate(TASKS):
    rep = R["representation"][task]
    pca_xy = np.array(rep["pca_xy"])
    labels_all = np.array(rep["labels_all"])
    tsne_xy = np.array(rep["tsne_xy"])
    tsne_labels = np.array(rep["tsne_labels"])

    ax = axes[row, 0]
    ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=labels_all, cmap="coolwarm", s=4, alpha=0.5)
    ev = rep["pca_explained_variance_ratio"]
    ax.set_xlabel(f"PC1 ({ev[0]*100:.0f}% var.)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.0f}% var.)")
    ax.set_title(f"{label}: PCA", fontsize=9)

    ax = axes[row, 1]
    ax.scatter(tsne_xy[:, 0], tsne_xy[:, 1], c=tsne_labels, cmap="coolwarm", s=5, alpha=0.6)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title(f"{label}: t-SNE", fontsize=9)
fig.suptitle("Feature-space representation, colored by label (solvent: stable/unstable; thermal: $T_{decomp}$ quartile)",
             y=1.01, fontsize=9)
fig.tight_layout()
savefig(fig, "figs14_representation.pdf")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
lines, labels_ = [], []
ax0b = axes[0].twinx()
for task, label, color in zip([t for t, _ in TASKS], [l for _, l in TASKS], ["#4472C4", "#ED7D31"]):
    lc = R["learning_curve"][task]["curve"]
    n = [c["train_size"] for c in lc]
    m = [c["metric_mean"] for c in lc]
    s = [c["metric_std"] for c in lc]
    ax0 = axes[0] if task.startswith("solvent") else ax0b
    ln = ax0.errorbar(n, m, yerr=s, marker="o", color=color, label=label)
    lines.append(ln)
    labels_.append(label)
    t_ = [c["train_seconds_mean"] for c in lc]
    axes[1].plot(n, t_, marker="o", color=color, label=label)
axes[0].set_xlabel("Training-set size")
axes[0].set_ylabel("ROC-AUC (solvent)", color="#4472C4")
ax0b.set_ylabel("MAE, $^\\circ$C (thermal)", color="#ED7D31")
axes[0].legend(lines, labels_, fontsize=7, loc="center right")
axes[1].set_xlabel("Training-set size")
axes[1].set_ylabel("Training time (s)")
axes[1].legend(fontsize=7)
axes[0].set_title("Learning curve (sample-size scaling)", fontsize=9)
axes[1].set_title("Computational scaling", fontsize=9)
fig.tight_layout()
savefig(fig, "figs15_learning_scaling.pdf")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
for ax, (task, label) in zip(axes, TASKS):
    rb = R["robustness"][task]
    sig = [c["sigma_frac_of_std"] for c in rb["curve"]]
    met = [c["metric"] for c in rb["curve"]]
    ax.plot(sig, met, "o-", color="#4472C4")
    ax.set_xlabel("Injected noise ($\\sigma$, fraction of feature std)")
    ax.set_ylabel("ROC-AUC" if rb["metric_name"] == "roc_auc" else rb["metric_name"].upper())
    ax.set_title(f"{label}\n(perturbed: {rb['perturbed_feature']})", fontsize=8)
fig.tight_layout()
savefig(fig, "figs16_noise_robustness.pdf")

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2))
for ax, (task, label) in zip(axes, TASKS):
    sl = R["slice"][task]["slices"]
    names = [s["slice"] for s in sl]
    if task.startswith("solvent"):
        vals = [s["roc_auc"] for s in sl]
        ax.set_ylabel("ROC-AUC")
    else:
        vals = [s["MAE"] for s in sl]
        ax.set_ylabel("MAE ($^\\circ$C)")
    ax.bar(names, vals, color="#4472C4")
    ax.set_title(label, fontsize=9)
fig.suptitle("Performance by pore-size (largest included diameter, $D_i$) tertile", y=1.04, fontsize=9)
fig.tight_layout()
savefig(fig, "figs17_slice_analysis.pdf")

print("All figures written to", FIGDIR)
