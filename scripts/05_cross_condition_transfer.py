import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"

SUFFIX_RE = re.compile(r"_(clean|manual|ion_b|SL|charged)$")


def normalize(name):
    return SUFFIX_RE.sub("", name.strip())


def load_solvent():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json") as f:
        entries = json.load(f)
    return {normalize(e["CoRE_name"]): e for e in entries if e.get("doi")}


def load_thermal():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "thermal" / "thermal_stability.json") as f:
        entries = json.load(f)
    return {normalize(e["CoRE_name"]): e for e in entries}


def load_water():
    with open(RAW / "water_and_acid" / "features_and_labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {normalize(r["MOF_name"]): r for r in rows}


def common_features(d1_feat_keys, d2_feat_keys):
    return sorted(set(d1_feat_keys) & set(d2_feat_keys))


# ---------------------------------------------------------------------------
# Part A: label-level empirical correlation (no ML, ground-truth labels only)
# ---------------------------------------------------------------------------

def label_correlation_binary_vs_continuous(bin_labels, cont_values, name_a, name_b):
    g0 = [c for b, c in zip(bin_labels, cont_values) if b == 0]
    g1 = [c for b, c in zip(bin_labels, cont_values) if b == 1]
    if len(g0) < 2 or len(g1) < 2:
        return {"note": "too few in one group for a t-test", "n_group0": len(g0), "n_group1": len(g1)}
    t, p = stats.ttest_ind(g1, g0, equal_var=False)
    r_pb, p_pb = stats.pointbiserialr(bin_labels, cont_values)
    return {
        "n_group0": len(g0), "n_group1": len(g1),
        "mean_group0": float(np.mean(g0)), "mean_group1": float(np.mean(g1)),
        "welch_t": float(t), "welch_p": float(p),
        "point_biserial_r": float(r_pb), "point_biserial_p": float(p_pb),
    }


def label_correlation_ordinal_vs_continuous(ordinal_labels, cont_values, name_a, name_b):
    rho, p = stats.spearmanr(ordinal_labels, cont_values)
    return {"n": len(ordinal_labels), "spearman_rho": float(rho), "spearman_p": float(p)}


def label_correlation_binary_vs_binary(a, b, name_a, name_b):
    table = pd.crosstab(pd.Series(a, name=name_a), pd.Series(b, name=name_b))
    try:
        chi2, p, dof, _ = stats.chi2_contingency(table)
    except ValueError:
        return {"note": "chi-square not computable (degenerate table)", "table": table.to_dict()}
    n = len(a)
    phi = np.sqrt(chi2 / n)
    return {"n": n, "chi2": float(chi2), "p": float(p), "phi_coefficient": float(phi),
            "contingency_table": {str(k): v for k, v in table.to_dict().items()}}


def label_correlation_ordinal_vs_binary(ordinal, binary, name_a, name_b):
    rho, p = stats.pointbiserialr(binary, ordinal)
    return {"n": len(ordinal), "point_biserial_r": float(rho), "point_biserial_p": float(p)}


def run_part_a(solvent, thermal, water):
    out = {}

    # solvent_label (binary) vs thermal_Tdecomp (continuous)
    common = sorted(set(solvent) & set(thermal))
    sl = [solvent[k]["assigned_solvent_removal_stability"] for k in common]
    td = [thermal[k]["assigned_T_decomp"] for k in common]
    out["solvent_vs_thermal"] = {
        "n_overlap": len(common),
        **label_correlation_binary_vs_continuous(sl, td, "solvent_label", "thermal_Tdecomp"),
    }

    # solvent_label (binary) vs water_label (4-class ordinal)
    common = sorted(set(solvent) & set(water))
    sl = [solvent[k]["assigned_solvent_removal_stability"] for k in common]
    wl = [int(water[k]["water_label"]) for k in common]
    r = label_correlation_binary_vs_continuous(sl, wl, "solvent_label", "water_label")
    r["n_overlap"] = len(common)
    out["solvent_vs_water_label"] = r

    # solvent_label vs acid/base/boiling (binary vs binary)
    for lab in ["acid_label", "base_label", "boiling_label"]:
        bl = [int(water[k][lab]) for k in common]
        r = label_correlation_binary_vs_binary(sl, bl, "solvent_label", lab)
        r["n_overlap"] = len(common)
        out[f"solvent_vs_{lab}"] = r

    # thermal_Tdecomp (continuous) vs water_label (ordinal)
    common = sorted(set(thermal) & set(water))
    td = [thermal[k]["assigned_T_decomp"] for k in common]
    wl = [int(water[k]["water_label"]) for k in common]
    r = label_correlation_ordinal_vs_continuous(wl, td, "water_label", "thermal_Tdecomp")
    r["n_overlap"] = len(common)
    out["thermal_vs_water_label"] = r

    # thermal_Tdecomp vs acid/base/boiling (continuous vs binary)
    for lab in ["acid_label", "base_label", "boiling_label"]:
        bl = [int(water[k][lab]) for k in common]
        r = label_correlation_binary_vs_continuous(bl, td, lab, "thermal_Tdecomp")
        r["n_overlap"] = len(common)
        out[f"thermal_vs_{lab}"] = r

    # triple overlap: all pairs, small-n, reported separately and flagged
    common3 = sorted(set(solvent) & set(thermal) & set(water))
    sl3 = [solvent[k]["assigned_solvent_removal_stability"] for k in common3]
    td3 = [thermal[k]["assigned_T_decomp"] for k in common3]
    wl3 = [int(water[k]["water_label"]) for k in common3]
    out["triple_overlap_n92"] = {
        "n": len(common3),
        "solvent_vs_thermal": label_correlation_binary_vs_continuous(sl3, td3, "solvent", "thermal"),
        "solvent_vs_water": label_correlation_binary_vs_continuous(sl3, wl3, "solvent", "water"),
        "thermal_vs_water": label_correlation_ordinal_vs_continuous(wl3, td3, "water", "thermal"),
        "caveat": "n=92 -- small sample size relative to the number of pairwise comparisons; treat as suggestive only",
    }
    return out


# ---------------------------------------------------------------------------
# Part B: model-based transfer -- train on full task-A data, score the
# overlap set, see if the transfer score predicts task B above a cheap
# single-feature baseline.
# ---------------------------------------------------------------------------

def run_part_b(solvent, thermal, water):
    out = {}
    solvent_feats = sorted(next(iter(solvent.values()))["features"].keys())
    thermal_feats = sorted(next(iter(thermal.values()))["features"].keys())

    # --- solvent-trained classifier -> transfer to water/acid/base/boiling ---
    names = sorted(solvent.keys())
    X = np.array([[solvent[n]["features"][f] for f in solvent_feats] for n in names])
    y = np.array([solvent[n]["assigned_solvent_removal_stability"] for n in names])
    clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    clf.fit(X, y)

    overlap_names = sorted(set(solvent) & set(water))
    Xo = np.array([[solvent[n]["features"][f] for f in solvent_feats] for n in overlap_names])
    transfer_score = clf.predict_proba(Xo)[:, 1]  # P(solvent-stable)
    baseline_feature = np.array([solvent[n]["features"]["Di"] for n in overlap_names])  # cheap single-feature baseline

    for lab in ["acid_label", "base_label", "boiling_label"]:
        yb = np.array([int(water[n][lab]) for n in overlap_names])
        if len(set(yb)) < 2:
            out[f"solvent_model_transfer_to_{lab}"] = {"note": "degenerate label in overlap set"}
            continue
        auc_transfer = roc_auc_score(yb, transfer_score)
        auc_baseline = roc_auc_score(yb, baseline_feature)
        out[f"solvent_model_transfer_to_{lab}"] = {
            "n": len(overlap_names),
            "transfer_score_roc_auc": float(auc_transfer),
            "cheap_baseline_Di_only_roc_auc": float(auc_baseline),
            "transfer_beats_cheap_baseline": bool(auc_transfer > auc_baseline),
        }

    wl = np.array([int(water[n]["water_label"]) for n in overlap_names])
    rho, p = stats.spearmanr(transfer_score, wl)
    rho_b, p_b = stats.spearmanr(baseline_feature, wl)
    out["solvent_model_transfer_to_water_label"] = {
        "n": len(overlap_names),
        "transfer_score_spearman_rho": float(rho), "transfer_score_spearman_p": float(p),
        "cheap_baseline_Di_only_spearman_rho": float(rho_b), "cheap_baseline_Di_only_spearman_p": float(p_b),
    }

    # --- thermal-trained regressor -> transfer to water/acid/base/boiling ---
    names_t = sorted(thermal.keys())
    Xt = np.array([[thermal[n]["features"][f] for f in thermal_feats] for n in names_t])
    yt = np.array([thermal[n]["assigned_T_decomp"] for n in names_t])
    reg = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    reg.fit(Xt, yt)

    overlap_names_t = sorted(set(thermal) & set(water))
    Xot = np.array([[thermal[n]["features"][f] for f in thermal_feats] for n in overlap_names_t])
    predicted_Tdecomp = reg.predict(Xot)

    for lab in ["acid_label", "base_label", "boiling_label"]:
        yb = np.array([int(water[n][lab]) for n in overlap_names_t])
        if len(set(yb)) < 2:
            out[f"thermal_model_transfer_to_{lab}"] = {"note": "degenerate label in overlap set"}
            continue
        auc_pred = roc_auc_score(yb, predicted_Tdecomp)
        out[f"thermal_model_transfer_to_{lab}"] = {
            "n": len(overlap_names_t),
            "predicted_Tdecomp_roc_auc": float(auc_pred),
        }

    wl_t = np.array([int(water[n]["water_label"]) for n in overlap_names_t])
    rho_t, p_t = stats.spearmanr(predicted_Tdecomp, wl_t)
    out["thermal_model_transfer_to_water_label"] = {
        "n": len(overlap_names_t),
        "predicted_Tdecomp_spearman_rho": float(rho_t), "predicted_Tdecomp_spearman_p": float(p_t),
    }

    return out


def main():
    solvent = load_solvent()
    thermal = load_thermal()
    water = load_water()

    print("=== Part A: label-level empirical correlation (ground truth, no ML) ===")
    part_a = run_part_a(solvent, thermal, water)
    print(json.dumps(part_a, indent=2, default=str))

    print("\n=== Part B: model-based cross-task transfer vs. cheap baseline ===")
    part_b = run_part_b(solvent, thermal, water)
    print(json.dumps(part_b, indent=2, default=str))

    out_path = PROCESSED / "cross_condition_transfer_results.json"
    with open(out_path, "w") as f:
        json.dump({"label_level_correlation": part_a, "model_based_transfer": part_b}, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
