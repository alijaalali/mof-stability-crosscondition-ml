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

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "font.family": "serif",
    "pdf.fonttype": 42,
})

COLOR_MODEL = "#4C72B0"
COLOR_BASELINE = "#C44E52"
COLOR_NAIVE = "#8172B2"
COLOR_CLUSTER = "#55A868"
COLOR_SIG = "#C44E52"
COLOR_NS = "#8C8C8C"


def load(name):
    with open(PROCESSED / name) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Figure 1 (main): multi-model benchmark, solvent-removal and thermal,
# against the published single-model baseline.
# ---------------------------------------------------------------------------

def figure_1_benchmark():
    p3 = load("baseline_results.json")
    solvent = next(r for r in p3 if r["task"] == "solvent_removal_stability")
    thermal = next(r for r in p3 if r["task"] == "thermal_decomposition_temperature")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    # Panel a: solvent-removal ROC-AUC
    names = list(solvent["models"].keys())
    aucs = [solvent["models"][m]["roc_auc"] for m in names]
    order = np.argsort(aucs)[::-1]
    names = [names[i] for i in order]
    aucs = [aucs[i] for i in order]
    ax = axes[0]
    ax.barh(range(len(names)), aucs, color=COLOR_MODEL)
    ax.axvline(solvent["published_reference"]["test_roc_auc"], color=COLOR_BASELINE,
               linestyle="--", linewidth=1.3, label="Published single ANN")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Test ROC-AUC")
    ax.set_title("(a) Solvent-removal stability", fontsize=9)
    ax.set_xlim(0.4, 0.9)
    ax.legend(loc="lower right", frameon=False, fontsize=7)

    # Panel b: thermal MAE
    names_t = list(thermal["models"].keys())
    maes = [thermal["models"][m]["MAE"] for m in names_t]
    order_t = np.argsort(maes)
    names_t = [names_t[i] for i in order_t]
    maes = [maes[i] for i in order_t]
    ax = axes[1]
    ax.barh(range(len(names_t)), maes, color=COLOR_MODEL)
    ax.axvline(thermal["published_reference"]["test_MAE_C"], color=COLOR_BASELINE,
               linestyle="--", linewidth=1.3, label="Published single ANN")
    ax.set_yticks(range(len(names_t)))
    ax.set_yticklabels(names_t, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Test MAE (°C)")
    ax.set_title("(b) Thermal decomposition", fontsize=9)
    ax.legend(loc="lower right", frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_benchmark.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2 (main): naive vs. source-level cluster bootstrap, 95% CI.
# ---------------------------------------------------------------------------

def figure_2_bootstrap():
    p4 = load("cluster_bootstrap_results.json")
    solvent = p4["solvent_removal_stability"]
    thermal = p4["thermal_decomposition_temperature"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    ax = axes[0]
    metrics = ["accuracy", "roc_auc", "mcc"]
    labels = ["Accuracy", "ROC-AUC", "MCC"]
    x = np.arange(len(metrics))
    width = 0.35
    for off, (method, color) in zip([-1, 1], [("naive_row_level_bootstrap", COLOR_NAIVE),
                                                ("source_level_cluster_bootstrap", COLOR_CLUSTER)]):
        point = [solvent[f"point_{'mcc' if m == 'mcc' else m}"] for m in metrics]
        lo = [solvent[method][f"{m}_95ci"][0] for m in metrics]
        hi = [solvent[method][f"{m}_95ci"][1] for m in metrics]
        err_lo = [p - l for p, l in zip(point, lo)]
        err_hi = [h - p for h, p in zip(hi, point)]
        ax.errorbar(x + off * width / 2, point, yerr=[err_lo, err_hi], fmt="o", color=color,
                    capsize=3, label="Naive row-level" if off == -1 else "Source-level cluster")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("(a) Solvent-removal stability", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower left")

    ax = axes[1]
    metrics_t = ["MAE", "RMSE"]
    x = np.arange(len(metrics_t))
    for off, (method, color) in zip([-1, 1], [("naive_row_level_bootstrap", COLOR_NAIVE),
                                                ("source_level_cluster_bootstrap", COLOR_CLUSTER)]):
        point = [thermal[f"point_{m}"] for m in metrics_t]
        lo = [thermal[method][f"{m}_95ci"][0] for m in metrics_t]
        hi = [thermal[method][f"{m}_95ci"][1] for m in metrics_t]
        err_lo = [p - l for p, l in zip(point, lo)]
        err_hi = [h - p for h, p in zip(hi, point)]
        ax.errorbar(x + off * width / 2, point, yerr=[err_lo, err_hi], fmt="o", color=color,
                    capsize=3, label="Naive row-level" if off == -1 else "Source-level cluster")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_t)
    ax.set_ylabel("°C")
    ax.set_title("(b) Thermal decomposition", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_cluster_bootstrap.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 (main): cross-condition transfer -- p-values for every pairwise
# label correlation, on a log scale, against the significance threshold.
# ---------------------------------------------------------------------------

def figure_3_transfer():
    p5 = load("cross_condition_transfer_results.json")
    corr = p5["label_level_correlation"]

    pairs, pvals, ns = [], [], []
    mapping = [
        ("solvent_vs_thermal", "Solvent – Thermal", "welch_p"),
        ("solvent_vs_water_label", "Solvent – Water", "welch_p"),
        ("solvent_vs_acid_label", "Solvent – Acid", "p"),
        ("solvent_vs_base_label", "Solvent – Base", "p"),
        ("solvent_vs_boiling_label", "Solvent – Boiling", "p"),
        ("thermal_vs_water_label", "Thermal – Water", "spearman_p"),
        ("thermal_vs_acid_label", "Thermal – Acid", "welch_p"),
        ("thermal_vs_base_label", "Thermal – Base", "welch_p"),
        ("thermal_vs_boiling_label", "Thermal – Boiling", "welch_p"),
    ]
    for key, label, pkey in mapping:
        entry = corr[key]
        pairs.append(label)
        pvals.append(entry[pkey])
        ns.append(entry.get("n_overlap", entry.get("n")))

    triple = corr["triple_overlap_n92"]["thermal_vs_water"]
    pairs.append("Thermal – Water\n($n{=}92$ subset)")
    pvals.append(triple["spearman_p"])
    ns.append(triple["n"])

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    y = np.arange(len(pairs))
    colors = [COLOR_SIG if p < 0.05 else COLOR_NS for p in pvals]
    ax.scatter(pvals, y, color=colors, s=50, zorder=3)
    for yi, p, n in zip(y, pvals, ns):
        ax.text(p * 1.3, yi, f"$n$={n}", va="center", fontsize=7)
    ax.axvline(0.05, color="black", linestyle=":", linewidth=1)
    ax.text(0.06, -0.9, "$\\alpha=0.05$", fontsize=7, ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 3)
    ax.set_ylim(-1.3, len(pairs) - 0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(pairs, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("$p$-value (log scale)")
    ax.set_title("Pairwise stability-condition correlation", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_cross_condition_transfer.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 (main): leave-one-metal-out degradation, all 6 tasks; and the
# abundance-vs-generalization pattern for solvent-removal.
# ---------------------------------------------------------------------------

def figure_4_extrapolation():
    p3 = load("baseline_results.json")
    p6 = load("leave_one_metal_out_results.json")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))

    tasks = ["solvent_removal_stability", "thermal_decomposition_temperature",
             "water_label", "acid_label", "base_label", "boiling_label"]
    task_labels = ["Solvent", "Thermal", "Water", "Acid", "Base", "Boiling"]

    random_split, lomo = [], []
    rf_solvent = next(r for r in p3 if r["task"] == "solvent_removal_stability")["models"]["RandomForest"]
    rf_thermal = next(r for r in p3 if r["task"] == "thermal_decomposition_temperature")["models"]["RandomForest"]
    rf_water = next(r for r in p3 if r["task"] == "water_label_4class")["models"]["RandomForest"]
    rf_acid = next(r for r in p3 if r["task"] == "acid_label")["models"]["RandomForest"]
    rf_base = next(r for r in p3 if r["task"] == "base_label")["models"]["RandomForest"]
    rf_boiling = next(r for r in p3 if r["task"] == "boiling_label")["models"]["RandomForest"]

    thermal_mae_scale = 100.0  # normalize MAE to a 0-1-like "1 - MAE/100" display scale
    random_split = [
        rf_solvent["roc_auc"],
        1 - rf_thermal["MAE"] / thermal_mae_scale,
        rf_water["balanced_accuracy"],
        rf_acid["roc_auc"],
        rf_base["roc_auc"],
        rf_boiling["roc_auc"],
    ]
    lomo = [
        p6["solvent_removal_stability"]["pooled_leave_one_metal_out"]["pooled_roc_auc"],
        1 - p6["thermal_decomposition_temperature"]["pooled_leave_one_metal_out"]["pooled_MAE"] / thermal_mae_scale,
        p6["water_label"]["pooled_leave_one_metal_out"]["pooled_balanced_accuracy"],
        p6["acid_label"]["pooled_leave_one_metal_out"]["pooled_roc_auc"],
        p6["base_label"]["pooled_leave_one_metal_out"]["pooled_roc_auc"],
        p6["boiling_label"]["pooled_leave_one_metal_out"]["pooled_roc_auc"],
    ]

    ax = axes[0]
    x = np.arange(len(tasks)) * 1.4
    width = 0.5
    ax.bar(x - width / 2, random_split, width, label="Random split", color=COLOR_MODEL)
    ax.bar(x + width / 2, lomo, width, label="Leave-one-metal-out", color=COLOR_BASELINE)
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=8, rotation=20, ha="right")
    ax.set_xlim(x[0] - 1.0, x[-1] + 1.0)
    ax.set_ylabel("Primary metric\n(task-specific scale, higher is better)", fontsize=8)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.text(x[-1] + 0.15, 0.53, "chance", fontsize=6.5, color="gray")
    ax.set_title("(a) Extrapolation gap, every task", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    ax = axes[1]
    per_metal = p6["solvent_removal_stability"]["per_metal_held_out_performance"]
    ns_metal = [v["n_test"] for k, v in per_metal.items() if k != "other_rare_metals"]
    aucs_metal = [v["roc_auc"] for k, v in per_metal.items() if k != "other_rare_metals"]
    labels_metal = [k for k in per_metal.keys() if k != "other_rare_metals"]
    ax.scatter(ns_metal, aucs_metal, color=COLOR_MODEL, s=35, zorder=3)
    # only label the two most abundant, lowest-generalizing metals; the high-AUC
    # rare-earth cluster at low n is described in the caption instead, to avoid
    # overlapping annotation text on closely spaced points
    for lab in ["Zn", "Cu"]:
        idx = labels_metal.index(lab)
        ax.annotate(lab, (ns_metal[idx], aucs_metal[idx]), fontsize=7,
                    xytext=(4, -3), textcoords="offset points")
    ax.set_xlabel("Rows for that metal ($n_\\mathrm{test}$ when held out)")
    ax.set_ylabel("Held-out ROC-AUC")
    ax.set_title("(b) Metal abundance vs.\\ generalization", fontsize=9)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIGDIR / "fig4_extrapolation.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# SI Figure S1: feature-importance cross-model agreement, thermal (strong)
# vs. solvent-removal (weak).
# ---------------------------------------------------------------------------

def figure_s1_feature_importance():
    p5s = load("sensitivity_analysis_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))

    for ax, task, title in zip(
        axes,
        ["thermal_decomposition_temperature", "solvent_removal_stability"],
        ["(a) Thermal decomposition (strong agreement)", "(b) Solvent-removal (weak agreement)"],
    ):
        by_model = p5s["feature_sensitivity"][task]["top15_by_model"]
        models = list(by_model.keys())
        all_feats = []
        for m in models:
            all_feats.extend(list(by_model[m].keys())[:6])
        all_feats = list(dict.fromkeys(all_feats))[:10]

        n_models = len(models)
        y = np.arange(len(all_feats))
        width = 0.8 / n_models
        colors = ["#4C72B0", "#DD8452", "#55A868"]
        for i, m in enumerate(models):
            vals = [by_model[m].get(f, 0.0) for f in all_feats]
            ax.barh(y + (i - n_models / 2) * width + width / 2, vals, width, label=m, color=colors[i % 3])
        ax.set_yticks(y)
        ax.set_yticklabels(all_feats, fontsize=6.5)
        ax.invert_yaxis()
        ax.set_xlabel("Permutation importance")
        ax.set_title(title, fontsize=8.5)
        ax.legend(frameon=False, fontsize=6.5)

    fig.tight_layout()
    fig.savefig(FIGDIR / "figs1_feature_importance.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# SI Figure S2: hyperparameter sensitivity sweep.
# ---------------------------------------------------------------------------

def figure_s2_hyperparameter():
    p5s = load("sensitivity_analysis_results.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    for ax, task, metric_key, title in zip(
        axes,
        ["solvent_removal_stability", "thermal_decomposition_temperature"],
        ["roc_auc", "MAE"],
        ["(a) Solvent-removal (ROC-AUC)", "(b) Thermal decomposition (MAE, °C)"],
    ):
        sweep = p5s["hyperparameter_sensitivity"][task]["sweep"]
        n_est_vals = sorted(set(s["n_estimators"] for s in sweep))
        depth_vals = sorted(set(s["max_depth"] for s in sweep), key=lambda d: (d is None, d))
        grid = np.zeros((len(depth_vals), len(n_est_vals)))
        for s in sweep:
            i = depth_vals.index(s["max_depth"])
            j = n_est_vals.index(s["n_estimators"])
            grid[i, j] = s[metric_key]
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(n_est_vals)))
        ax.set_xticklabels(n_est_vals)
        ax.set_yticks(range(len(depth_vals)))
        ax.set_yticklabels(["None" if d is None else d for d in depth_vals])
        ax.set_xlabel("n_estimators")
        ax.set_ylabel("max_depth")
        ax.set_title(title, fontsize=8.5)
        for i in range(len(depth_vals)):
            for j in range(len(n_est_vals)):
                ax.text(j, i, f"{grid[i, j]:.3g}", ha="center", va="center", fontsize=6, color="white")
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    fig.savefig(FIGDIR / "figs2_hyperparameter_sensitivity.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# SI Figure S3: full per-metal leave-one-metal-out bars, solvent + thermal.
# ---------------------------------------------------------------------------

def figure_s3_full_lomo():
    p6 = load("leave_one_metal_out_results.json")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4))

    ax = axes[0]
    per_metal = p6["solvent_removal_stability"]["per_metal_held_out_performance"]
    items = sorted(per_metal.items(), key=lambda kv: kv[1]["roc_auc"] if kv[1]["roc_auc"] is not None else 0, reverse=True)
    labels = [k for k, v in items]
    vals = [v["roc_auc"] if v["roc_auc"] is not None else 0 for k, v in items]
    colors = [COLOR_MODEL if lab != "other_rare_metals" else "#999999" for lab in labels]
    ax.bar(range(len(labels)), vals, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6.5)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_ylabel("Held-out ROC-AUC")
    ax.set_title("(a) Solvent-removal stability, every held-out metal", fontsize=8.5)

    ax = axes[1]
    per_metal_t = p6["thermal_decomposition_temperature"]["per_metal_held_out_performance"]
    items_t = sorted(per_metal_t.items(), key=lambda kv: kv[1]["MAE"])
    labels_t = [k for k, v in items_t]
    vals_t = [v["MAE"] for k, v in items_t]
    colors_t = [COLOR_MODEL if lab != "other_rare_metals" else "#999999" for lab in labels_t]
    ax.bar(range(len(labels_t)), vals_t, color=colors_t)
    ax.set_xticks(range(len(labels_t)))
    ax.set_xticklabels(labels_t, rotation=90, fontsize=6.5)
    ax.set_ylabel("Held-out MAE (°C)")
    ax.set_title("(b) Thermal decomposition, every held-out metal", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGDIR / "figs3_full_lomo.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# SI Figure S4: dataset harmonization summary.
# ---------------------------------------------------------------------------

def figure_s4_harmonization():
    overlap = load("overlap_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax = axes[0]
    cats = ["Solvent-removal", "Thermal", "Water/acid/base/boiling"]
    counts = [overlap["n_solvent_labeled"], overlap["n_thermal_labeled"], overlap["n_water_acid_labeled"]]
    ax.bar(cats, counts, color=COLOR_MODEL)
    for i, c in enumerate(counts):
        ax.text(i, c + 50, str(c), ha="center", fontsize=7.5)
    ax.set_ylabel("Labeled MOFs")
    ax.set_title("(a) Per-source dataset size", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7)

    ax = axes[1]
    cats2 = ["Exactly 1\nsource", "Exactly 2\nsources", "All 3\nsources"]
    vals2 = [3625, 1251, overlap["overlap_all_three"]]
    ax.bar(cats2, vals2, color=COLOR_CLUSTER)
    for i, c in enumerate(vals2):
        ax.text(i, c + 50, str(c), ha="center", fontsize=7.5)
    ax.set_ylabel("Unique MOFs")
    ax.set_title(f"(b) Source overlap, {overlap['total_unique_MOF_identifiers']} unique MOFs total", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGDIR / "figs4_harmonization.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure_1_benchmark()
    figure_2_bootstrap()
    figure_3_transfer()
    figure_4_extrapolation()
    figure_s1_feature_importance()
    figure_s2_hyperparameter()
    figure_s3_full_lomo()
    figure_s4_harmonization()
    print("All figures written to", FIGDIR)
