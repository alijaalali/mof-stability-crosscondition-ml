import csv
import json
import math
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score, matthews_corrcoef, confusion_matrix,
)

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"

SUFFIX_RE = re.compile(r"_(clean|manual|ion_b|SL|charged)$")
MIN_METAL_N = 25  # minimum rows for a metal to get its own leave-one-out fold


def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom == 0, 1e-9, denom)
    return float(np.mean(np.abs(y_pred - y_true) / denom) * 100.0)


def msle(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    y_true_c = np.clip(y_true, a_min=0, a_max=None)
    y_pred_c = np.clip(y_pred, a_min=0, a_max=None)
    return float(np.mean((np.log1p(y_true_c) - np.log1p(y_pred_c)) ** 2))


def mase(y_true, y_pred, y_train):
    y_true, y_pred, y_train = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float), np.asarray(y_train, dtype=float)
    naive_pred = np.mean(y_train)
    naive_mae = np.mean(np.abs(y_train - naive_pred))
    if naive_mae == 0:
        return None
    return float(np.mean(np.abs(y_true - y_pred)) / naive_mae)

# Periodic table, Z -> symbol, for the range actually observed in this data (3-92)
Z_TO_SYMBOL = {
    3: "Li", 4: "Be", 11: "Na", 12: "Mg", 13: "Al", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca",
    21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu",
    30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr", 37: "Rb", 38: "Sr",
    39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag",
    48: "Cd", 49: "In", 50: "Sn", 51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba",
    57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy",
    67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu", 72: "Hf", 73: "Ta", 74: "W", 75: "Re",
    77: "Ir", 80: "Hg", 81: "Tl", 82: "Pb", 83: "Bi", 84: "Po", 90: "Th", 92: "U",
}


def normalize(name):
    return SUFFIX_RE.sub("", name.strip())


def derive_metal_Z(feat_dict):
    v = feat_dict.get("mc-Z-0-all")
    if v is None or v <= 0:
        return None
    return int(round(math.sqrt(v)))


def make_metal_groups(z_list):
    """Metals with >=MIN_METAL_N rows get their own fold; everything else -> 'other_rare_metals'."""
    counts = Counter(z_list)
    big_metals = {z for z, n in counts.items() if n >= MIN_METAL_N}
    groups = []
    for z in z_list:
        groups.append(Z_TO_SYMBOL.get(z, f"Z{z}") if z in big_metals else "other_rare_metals")
    return groups, {Z_TO_SYMBOL.get(z, f"Z{z}"): n for z, n in counts.items() if z in big_metals}


def leave_one_group_out_classification(X, y, groups, class_weight=None):
    groups = np.array(groups)
    unique_groups = sorted(set(groups))
    per_group = {}
    all_true, all_pred, all_prob = [], [], []
    binary = len(set(y)) == 2
    for g in unique_groups:
        test_mask = groups == g
        train_mask = ~test_mask
        if test_mask.sum() < 5 or len(set(y[train_mask])) < 2:
            continue
        model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight=class_weight)
        model.fit(X[train_mask], y[train_mask])
        pred = model.predict(X[test_mask])
        yt = y[test_mask]
        entry = {"n_test": int(test_mask.sum()), "accuracy": float(accuracy_score(yt, pred))}
        if binary:
            try:
                prob = model.predict_proba(X[test_mask])[:, 1]
                entry["roc_auc"] = float(roc_auc_score(yt, prob)) if len(set(yt)) == 2 else None
                all_prob.extend(prob)
            except Exception:
                entry["roc_auc"] = None
            entry["f1"] = float(f1_score(yt, pred, zero_division=0))
            entry["precision"] = float(precision_score(yt, pred, zero_division=0))
            entry["recall_sensitivity"] = float(recall_score(yt, pred, zero_division=0))
            tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
            entry["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else None
            entry["matthews_corrcoef"] = float(matthews_corrcoef(yt, pred))
        else:
            entry["balanced_accuracy"] = float(balanced_accuracy_score(yt, pred))
            entry["macro_f1"] = float(f1_score(yt, pred, average="macro", zero_division=0))
            entry["matthews_corrcoef"] = float(matthews_corrcoef(yt, pred))
        per_group[g] = entry
        all_true.extend(yt)
        all_pred.extend(pred)

    pooled = {"n_total": len(all_true), "pooled_accuracy": float(accuracy_score(all_true, all_pred)),
              "pooled_matthews_corrcoef": float(matthews_corrcoef(all_true, all_pred))}
    if binary and all_prob and len(all_prob) == len(all_true):
        try:
            pooled["pooled_roc_auc"] = float(roc_auc_score(all_true, all_prob))
        except Exception:
            pooled["pooled_roc_auc"] = None
        pooled["pooled_f1"] = float(f1_score(all_true, all_pred, zero_division=0))
        pooled["pooled_precision"] = float(precision_score(all_true, all_pred, zero_division=0))
        pooled["pooled_recall_sensitivity"] = float(recall_score(all_true, all_pred, zero_division=0))
        tn, fp, fn, tp = confusion_matrix(all_true, all_pred, labels=[0, 1]).ravel()
        pooled["pooled_specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    else:
        pooled["pooled_balanced_accuracy"] = float(balanced_accuracy_score(all_true, all_pred))
        pooled["pooled_macro_f1"] = float(f1_score(all_true, all_pred, average="macro", zero_division=0))
    return per_group, pooled


def leave_one_group_out_regression(X, y, groups):
    groups = np.array(groups)
    unique_groups = sorted(set(groups))
    per_group = {}
    all_true, all_pred = [], []
    for g in unique_groups:
        test_mask = groups == g
        train_mask = ~test_mask
        if test_mask.sum() < 5:
            continue
        model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        model.fit(X[train_mask], y[train_mask])
        pred = model.predict(X[test_mask])
        yt = y[test_mask]
        per_group[g] = {"n_test": int(test_mask.sum()), "MAE": float(mean_absolute_error(yt, pred)),
                         "RMSE": float(np.sqrt(mean_squared_error(yt, pred))),
                         "SMAPE": smape(yt, pred), "MSLE": msle(yt, pred),
                         "MASE": mase(yt, pred, y[train_mask])}
        all_true.extend(yt)
        all_pred.extend(pred)
    pooled = {"n_total": len(all_true), "pooled_MAE": float(mean_absolute_error(all_true, all_pred)),
              "pooled_RMSE": float(np.sqrt(mean_squared_error(all_true, all_pred))),
              "pooled_R2": float(r2_score(all_true, all_pred)),
              "pooled_SMAPE": smape(all_true, all_pred), "pooled_MSLE": msle(all_true, all_pred),
              "pooled_MASE": mase(all_true, all_pred, y)}
    return per_group, pooled


# ---------------------------------------------------------------------------
# Task loaders
# ---------------------------------------------------------------------------

def run_solvent():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json") as f:
        entries = json.load(f)
    rows, labels, zs = [], [], []
    for e in entries:
        if e.get("assigned_solvent_removal_stability") is None or not e.get("doi"):
            continue
        z = derive_metal_Z(e["features"])
        if z is None:
            continue
        rows.append(e["features"])
        labels.append(e["assigned_solvent_removal_stability"])
        zs.append(z)
    feats = sorted(rows[0].keys())
    X = np.array([[r[f] for f in feats] for r in rows])
    y = np.array(labels)
    groups, big_metal_counts = make_metal_groups(zs)
    per_group, pooled = leave_one_group_out_classification(X, y, groups)
    return {"task": "solvent_removal_stability", "metal_fold_sizes": big_metal_counts,
            "per_metal_held_out_performance": per_group, "pooled_leave_one_metal_out": pooled}


def run_thermal():
    tdir = RAW / "zenodo_scidata" / "extracted" / "SciData" / "models" / "thermal"
    dfs = [pd.read_csv(tdir / f"{s}.csv") for s in ("train", "val", "test")]
    df = pd.concat(dfs, ignore_index=True)
    non_feat = {"T", "filename", "0", "CoRE_name", "refcode", "name"}
    feats = [c for c in df.columns if c not in non_feat]
    zs = [int(round(math.sqrt(v))) if v and v > 0 else None for v in df["mc-Z-0-all"]]
    mask = [z is not None for z in zs]
    df = df[mask].reset_index(drop=True)
    zs = [z for z, m in zip(zs, mask) if m]
    X = df[feats].astype(float).fillna(0.0).values
    y = df["T"].astype(float).values
    groups, big_metal_counts = make_metal_groups(zs)
    per_group, pooled = leave_one_group_out_regression(X, y, groups)
    return {"task": "thermal_decomposition_temperature", "metal_fold_sizes": big_metal_counts,
            "per_metal_held_out_performance": per_group, "pooled_leave_one_metal_out": pooled}


def run_water_acid_task(label_col, class_weight="balanced"):
    df = pd.read_csv(RAW / "water_and_acid" / "features_and_labels.csv")
    df = df.dropna(subset=[label_col])
    feats = [c for c in df.columns if c not in
             ("MOF_name", "data_set", "water_label", "acid_label", "base_label", "boiling_label")]
    zs = [int(round(math.sqrt(v))) if v and v > 0 else None for v in df["mc-Z-0-all"]]
    mask = [z is not None for z in zs]
    df = df[mask].reset_index(drop=True)
    zs = [z for z, m in zip(zs, mask) if m]
    X = df[feats].astype(float).fillna(0.0).values
    y = df[label_col].astype(int).values
    groups, big_metal_counts = make_metal_groups(zs)
    per_group, pooled = leave_one_group_out_classification(X, y, groups, class_weight=class_weight)
    return {"task": label_col, "metal_fold_sizes": big_metal_counts,
            "per_metal_held_out_performance": per_group, "pooled_leave_one_metal_out": pooled}


def main():
    all_results = {}

    print("=== solvent_removal_stability: leave-one-metal-out ===")
    r = run_solvent()
    all_results[r["task"]] = r
    print(json.dumps(r, indent=2))

    print("\n=== thermal_decomposition_temperature: leave-one-metal-out ===")
    r = run_thermal()
    all_results[r["task"]] = r
    print(json.dumps(r, indent=2))

    for label_col in ["water_label", "acid_label", "base_label", "boiling_label"]:
        print(f"\n=== {label_col}: leave-one-metal-out ===")
        r = run_water_acid_task(label_col)
        all_results[r["task"]] = r
        print(json.dumps(r, indent=2))

    out_path = PROCESSED / "leave_one_metal_out_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nWrote {out_path}")

    print("\n=== Summary: pooled leave-one-metal-out vs baseline (random-split)  performance ===")
    for task, r in all_results.items():
        print(task, "->", r["pooled_leave_one_metal_out"])


if __name__ == "__main__":
    main()
