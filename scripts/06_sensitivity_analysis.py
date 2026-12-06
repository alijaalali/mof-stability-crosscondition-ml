import csv
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, make_scorer, mean_absolute_error
from scipy.stats import spearmanr
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"

SUFFIX_RE = re.compile(r"_(clean|manual|ion_b|SL|charged)$")
N_REPEATS = 10
RANDOM_STATE = 42


def normalize(name):
    return SUFFIX_RE.sub("", name.strip())


# ---------------------------------------------------------------------------
# Data loaders (mirrors scripts 03/04/05)
# ---------------------------------------------------------------------------

def load_solvent_split():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json") as f:
        entries = json.load(f)
    rows = []
    for e in entries:
        if e.get("assigned_solvent_removal_stability") is None or not e.get("doi"):
            continue
        row = dict(e["features"])
        row["_label"] = e["assigned_solvent_removal_stability"]
        row["_partition"] = e.get("partition")
        rows.append(row)
    df = pd.DataFrame(rows)
    feats = [c for c in df.columns if not c.startswith("_")]
    train = df[df["_partition"].isin(["train", "val"])]
    test = df[df["_partition"] == "test"]
    return train[feats].astype(float).fillna(0.0).values, train["_label"].astype(int).values, \
        test[feats].astype(float).fillna(0.0).values, test["_label"].astype(int).values, feats


def load_thermal_split():
    tdir = RAW / "zenodo_scidata" / "extracted" / "SciData" / "models" / "thermal"
    train = pd.read_csv(tdir / "train.csv")
    val = pd.read_csv(tdir / "val.csv")
    test = pd.read_csv(tdir / "test.csv")
    non_feat = {"T", "filename", "0", "CoRE_name", "refcode", "name"}
    feats = [c for c in train.columns if c not in non_feat]
    Xtr = pd.concat([train[feats], val[feats]]).astype(float).fillna(0.0).values
    ytr = pd.concat([train["T"], val["T"]]).astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["T"].astype(float).values
    return Xtr, ytr, Xte, yte, feats


def load_wa_split(label_col, split_path=None, seed=42):
    df = pd.read_csv(RAW / "water_and_acid" / "features_and_labels.csv")
    df["_name"] = df["MOF_name"].apply(normalize)
    df = df.dropna(subset=[label_col])
    feats = [c for c in df.columns if c not in
             ("MOF_name", "_name", "data_set", "water_label", "acid_label", "base_label", "boiling_label")]
    if split_path:
        with open(split_path, newline="") as f:
            split_map = {normalize(r["MOF_name"]): r["split_0"] for r in csv.DictReader(f)}
        df["_split"] = df["_name"].map(split_map)
        df = df[df["_split"].isin(["train", "test"])]
        train = df[df["_split"] == "train"]
        test = df[df["_split"] == "test"]
    else:
        from sklearn.model_selection import train_test_split
        train, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[label_col])
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train[label_col].astype(int).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[label_col].astype(int).values
    return Xtr, ytr, Xte, yte, feats


# ---------------------------------------------------------------------------
# Part A: permutation-importance feature sensitivity, computed with 3
# DIFFERENT model families per task, then compared for agreement.
# ---------------------------------------------------------------------------

def three_classifiers(class_weight=None):
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, class_weight=class_weight),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, class_weight=class_weight),
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, class_weight=class_weight),
    }


def three_regressors():
    return {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "LightGBM": lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                       random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1),
    }


def feature_sensitivity_classification(name, Xtr, ytr, Xte, yte, feats, class_weight=None):
    models = three_classifiers(class_weight)
    scorer = "roc_auc" if len(set(ytr)) == 2 else "balanced_accuracy"
    importances = {}
    for mname, model in models.items():
        model.fit(Xtr, ytr)
        r = permutation_importance(model, Xte, yte, scoring=scorer, n_repeats=N_REPEATS,
                                     random_state=RANDOM_STATE, n_jobs=-1)
        order = np.argsort(r.importances_mean)[::-1]
        importances[mname] = {feats[i]: float(r.importances_mean[i]) for i in order[:15]}

    # cross-model agreement: Spearman rank correlation of FULL importance vectors
    mnames = list(models.keys())
    agreements = {}
    full_vecs = {}
    for mname, model in models.items():
        model.fit(Xtr, ytr)
        r = permutation_importance(model, Xte, yte, scoring=scorer, n_repeats=N_REPEATS,
                                     random_state=RANDOM_STATE, n_jobs=-1)
        full_vecs[mname] = r.importances_mean
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            rho, p = spearmanr(full_vecs[mnames[i]], full_vecs[mnames[j]])
            agreements[f"{mnames[i]}_vs_{mnames[j]}"] = {"spearman_rho": float(rho), "spearman_p": float(p)}

    return {"task": name, "scoring": scorer, "top15_by_model": importances,
            "cross_model_rank_agreement": agreements}


def feature_sensitivity_regression(name, Xtr, ytr, Xte, yte, feats):
    models = three_regressors()
    scorer = make_scorer(lambda yt, yp: -mean_absolute_error(yt, yp))
    importances = {}
    full_vecs = {}
    for mname, model in models.items():
        model.fit(Xtr, ytr)
        r = permutation_importance(model, Xte, yte, scoring=scorer, n_repeats=N_REPEATS,
                                     random_state=RANDOM_STATE, n_jobs=-1)
        order = np.argsort(r.importances_mean)[::-1]
        importances[mname] = {feats[i]: float(r.importances_mean[i]) for i in order[:15]}
        full_vecs[mname] = r.importances_mean

    mnames = list(models.keys())
    agreements = {}
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            rho, p = spearmanr(full_vecs[mnames[i]], full_vecs[mnames[j]])
            agreements[f"{mnames[i]}_vs_{mnames[j]}"] = {"spearman_rho": float(rho), "spearman_p": float(p)}

    return {"task": name, "scoring": "negative_MAE", "top15_by_model": importances,
            "cross_model_rank_agreement": agreements}


# ---------------------------------------------------------------------------
# Part B: hyperparameter sensitivity sweep (champion model = RandomForest)
# ---------------------------------------------------------------------------

def hyperparam_sweep_classification(name, Xtr, ytr, Xte, yte, binary=True, class_weight=None):
    from sklearn.metrics import balanced_accuracy_score
    metric_name = "roc_auc" if binary else "balanced_accuracy"
    results = []
    for n_est in [50, 100, 300, 500]:
        for max_depth in [None, 10, 20]:
            model = RandomForestClassifier(n_estimators=n_est, max_depth=max_depth,
                                            random_state=RANDOM_STATE, n_jobs=-1, class_weight=class_weight)
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            if binary:
                prob = model.predict_proba(Xte)[:, 1]
                metric = float(roc_auc_score(yte, prob))
            else:
                metric = float(balanced_accuracy_score(yte, pred))
            results.append({"n_estimators": n_est, "max_depth": max_depth, metric_name: metric})
    values = [r[metric_name] for r in results]
    return {"task": name, "sweep": results,
            "metric_range": [min(values), max(values)],
            "metric_spread": round(max(values) - min(values), 4)}


def hyperparam_sweep_regression(name, Xtr, ytr, Xte, yte):
    results = []
    for n_est in [50, 100, 300, 500]:
        for max_depth in [None, 10, 20]:
            model = RandomForestRegressor(n_estimators=n_est, max_depth=max_depth,
                                           random_state=RANDOM_STATE, n_jobs=-1)
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            mae = float(mean_absolute_error(yte, pred))
            results.append({"n_estimators": n_est, "max_depth": max_depth, "MAE": mae})
    values = [r["MAE"] for r in results]
    return {"task": name, "sweep": results,
            "metric_range": [min(values), max(values)],
            "metric_spread": round(max(values) - min(values), 4)}


def main():
    out = {"n_permutation_repeats": N_REPEATS, "feature_sensitivity": {}, "hyperparameter_sensitivity": {}}

    print("=== Loading tasks ===")
    tasks_clf = {}
    Xtr, ytr, Xte, yte, feats = load_solvent_split()
    tasks_clf["solvent_removal_stability"] = (Xtr, ytr, Xte, yte, feats, True, None)

    Xtr, ytr, Xte, yte, feats = load_wa_split("water_label", RAW / "water_and_acid" / "split_water_label.csv")
    tasks_clf["water_label_4class"] = (Xtr, ytr, Xte, yte, feats, False, "balanced")

    Xtr, ytr, Xte, yte, feats = load_wa_split("acid_label", RAW / "water_and_acid" / "split_acid_label.csv")
    tasks_clf["acid_label"] = (Xtr, ytr, Xte, yte, feats, True, "balanced")

    Xtr, ytr, Xte, yte, feats = load_wa_split("base_label", None)
    tasks_clf["base_label"] = (Xtr, ytr, Xte, yte, feats, True, "balanced")

    Xtr, ytr, Xte, yte, feats = load_wa_split("boiling_label", None)
    tasks_clf["boiling_label"] = (Xtr, ytr, Xte, yte, feats, True, "balanced")

    Xtr_t, ytr_t, Xte_t, yte_t, feats_t = load_thermal_split()

    print("=== Part A: feature-importance sensitivity across 3 model families ===")
    for name, (Xtr, ytr, Xte, yte, feats, binary, cw) in tasks_clf.items():
        print(f"-- {name} --")
        r = feature_sensitivity_classification(name, Xtr, ytr, Xte, yte, feats, class_weight=cw)
        out["feature_sensitivity"][name] = r
        print(json.dumps({k: v for k, v in r.items() if k != "top15_by_model"}, indent=2))

    print("-- thermal_decomposition_temperature --")
    r = feature_sensitivity_regression("thermal_decomposition_temperature", Xtr_t, ytr_t, Xte_t, yte_t, feats_t)
    out["feature_sensitivity"]["thermal_decomposition_temperature"] = r
    print(json.dumps({k: v for k, v in r.items() if k != "top15_by_model"}, indent=2))

    print("\n=== Part B: hyperparameter sensitivity sweep (RandomForest) ===")
    for name, (Xtr, ytr, Xte, yte, feats, binary, cw) in tasks_clf.items():
        r = hyperparam_sweep_classification(name, Xtr, ytr, Xte, yte, binary=binary, class_weight=cw)
        out["hyperparameter_sensitivity"][name] = r
        print(f"{name}: metric spread across hyperparams = {r['metric_spread']}")

    r = hyperparam_sweep_regression("thermal_decomposition_temperature", Xtr_t, ytr_t, Xte_t, yte_t)
    out["hyperparameter_sensitivity"]["thermal_decomposition_temperature"] = r
    print(f"thermal_decomposition_temperature: MAE spread across hyperparams = {r['metric_spread']}")

    out_path = PROCESSED / "sensitivity_analysis_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
