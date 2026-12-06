import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from scipy.stats import mannwhitneyu

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"

SUFFIX_RE = re.compile(r"_(clean|manual|ion_b|SL|charged)$")


def normalize(name):
    return SUFFIX_RE.sub("", name.strip())


# ---------------------------------------------------------------------------
# A. Lorenz curve + Gini coefficient, training-set source-paper concentration
# ---------------------------------------------------------------------------

def gini(counts):
    counts = np.sort(np.array(counts, dtype=float))
    n = len(counts)
    cum = np.cumsum(counts)
    cum = np.insert(cum, 0, 0)
    lorenz_y = cum / cum[-1]
    lorenz_x = np.arange(n + 1) / n
    # Gini via the trapezoidal-area formula relative to the equality line
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    area_under_lorenz = trapezoid(lorenz_y, lorenz_x)
    g = 1 - 2 * area_under_lorenz
    return float(g), lorenz_x.tolist(), lorenz_y.tolist()


def source_concentration():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json") as f:
        sd = json.load(f)
    sd_train = [e["doi"] for e in sd if e.get("partition") in ("train", "val") and e.get("doi")]
    from collections import Counter
    sd_counts = list(Counter(sd_train).values())
    g_sd, x_sd, y_sd = gini(sd_counts)

    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "thermal" / "thermal_stability.json") as f:
        td = json.load(f)
    td_train = [e["doi"] for e in td if e.get("partition") in ("train", "val") and e.get("doi")]
    td_counts = list(Counter(td_train).values())
    g_td, x_td, y_td = gini(td_counts)

    return {
        "solvent_removal": {"gini": g_sd, "lorenz_x": x_sd, "lorenz_y": y_sd,
                             "n_sources": len(sd_counts), "n_rows": len(sd_train)},
        "thermal_decomposition": {"gini": g_td, "lorenz_x": x_td, "lorenz_y": y_td,
                                   "n_sources": len(td_counts), "n_rows": len(td_train)},
    }


# ---------------------------------------------------------------------------
# B. Confusion matrix, water stability 4-class, champion model
# ---------------------------------------------------------------------------

def water_confusion_matrix():
    import csv
    df = pd.read_csv(RAW / "water_and_acid" / "features_and_labels.csv")
    df["_name"] = df["MOF_name"].apply(normalize)
    df = df.dropna(subset=["water_label"])
    with open(RAW / "water_and_acid" / "split_water_label.csv", newline="") as f:
        split_map = {normalize(r["MOF_name"]): r["split_0"] for r in csv.DictReader(f)}
    df["_split"] = df["_name"].map(split_map)
    df = df[df["_split"].isin(["train", "test"])]
    train = df[df["_split"] == "train"]
    test = df[df["_split"] == "test"]

    feats = [c for c in df.columns if c not in
             ("MOF_name", "_name", "_split", "data_set", "water_label", "acid_label", "base_label", "boiling_label")]
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train["water_label"].astype(int).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["water_label"].astype(int).values

    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    labels = sorted(set(yte) | set(ytr))
    cm = confusion_matrix(yte, pred, labels=labels)
    return {"labels": [int(l) for l in labels], "confusion_matrix": cm.tolist(), "n_test": len(yte)}


# ---------------------------------------------------------------------------
# C. Metal-group comparison (lanthanide vs. transition-metal vs. other),
# using the per-metal leave-one-metal-out results already computed.
# ---------------------------------------------------------------------------

LANTHANIDES = {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
TRANSITION_METALS = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
                      "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
                      "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"}


def metal_group(symbol):
    if symbol in LANTHANIDES:
        return "lanthanide"
    if symbol in TRANSITION_METALS:
        return "transition_metal"
    return "other"


def metal_group_comparison():
    with open(PROCESSED / "leave_one_metal_out_results.json") as f:
        p6 = json.load(f)

    out = {}

    per_metal = p6["solvent_removal_stability"]["per_metal_held_out_performance"]
    groups = {"lanthanide": [], "transition_metal": [], "other": []}
    for metal, v in per_metal.items():
        if metal == "other_rare_metals" or v.get("roc_auc") is None:
            continue
        groups[metal_group(metal)].append(v["roc_auc"])
    u_stat, p_val = mannwhitneyu(groups["lanthanide"], groups["transition_metal"], alternative="two-sided")
    out["solvent_removal_stability"] = {
        "group_values": groups,
        "group_means": {k: (float(np.mean(v)) if v else None) for k, v in groups.items()},
        "mannwhitney_lanthanide_vs_transition_metal": {"U": float(u_stat), "p": float(p_val)},
    }

    per_metal_t = p6["thermal_decomposition_temperature"]["per_metal_held_out_performance"]
    groups_t = {"lanthanide": [], "transition_metal": [], "other": []}
    for metal, v in per_metal_t.items():
        if metal == "other_rare_metals":
            continue
        groups_t[metal_group(metal)].append(v["MAE"])
    u_stat_t, p_val_t = mannwhitneyu(groups_t["lanthanide"], groups_t["transition_metal"], alternative="two-sided")
    out["thermal_decomposition_temperature"] = {
        "group_values": groups_t,
        "group_means": {k: (float(np.mean(v)) if v else None) for k, v in groups_t.items()},
        "mannwhitney_lanthanide_vs_transition_metal": {"U": float(u_stat_t), "p": float(p_val_t)},
    }
    return out


def main():
    print("=== A. Training-set source concentration: Gini coefficient ===")
    conc = source_concentration()
    print({k: {kk: vv for kk, vv in v.items() if kk != "lorenz_x" and kk != "lorenz_y"} for k, v in conc.items()})

    print("\n=== B. Water-stability confusion matrix ===")
    cm = water_confusion_matrix()
    print(cm)

    print("\n=== C. Metal-group comparison (lanthanide vs. transition metal) ===")
    mg = metal_group_comparison()
    for task, r in mg.items():
        print(task, "means:", r["group_means"], "Mann-Whitney:", r["mannwhitney_lanthanide_vs_transition_metal"])

    out_path = PROCESSED / "additional_analyses_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "source_concentration": conc,
            "water_confusion_matrix": cm,
            "metal_group_comparison": mg,
        }, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
