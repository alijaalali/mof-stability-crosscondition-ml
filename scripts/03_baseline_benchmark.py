import csv
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    BaggingClassifier, BaggingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge, ElasticNet
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_score, recall_score, matthews_corrcoef, confusion_matrix,
    median_absolute_error, mean_absolute_percentage_error, max_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")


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


BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
MODELS = BASE / "models"
MODELS.mkdir(parents=True, exist_ok=True)

SUFFIX_RE = re.compile(r"_(clean|manual|ion_b|SL|charged)$")


def normalize(name):
    return SUFFIX_RE.sub("", name.strip())


# ---------------------------------------------------------------------------
# 12-model-family registry, shared across all 6 tasks.
# "needs_scaling" models get the StandardScaler-transformed features;
# tree/boosting models get raw features (scale-invariant, and keeping raw
# values matches how the original RAC/geometric descriptors are normally
# used in this literature).
# ---------------------------------------------------------------------------

def make_classifiers(class_weight=None, scale_pos_weight=1.0):
    return {
        "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=42,
                                                  n_jobs=-1, class_weight=class_weight), False),
        "ExtraTrees": (ExtraTreesClassifier(n_estimators=300, random_state=42,
                                             n_jobs=-1, class_weight=class_weight), False),
        "GradientBoosting": (GradientBoostingClassifier(n_estimators=200, max_depth=3,
                                                          random_state=42), False),
        "HistGradientBoosting": (HistGradientBoostingClassifier(random_state=42), False),
        "XGBoost": (xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                       random_state=42, n_jobs=-1, eval_metric="logloss",
                                       scale_pos_weight=scale_pos_weight), False),
        "LightGBM": (lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                                         random_state=42, n_jobs=-1, verbosity=-1,
                                         class_weight=class_weight), False),
        "AdaBoost": (AdaBoostClassifier(n_estimators=200, random_state=42), False),
        "Bagging": (BaggingClassifier(n_estimators=100, random_state=42, n_jobs=-1), False),
        "LogisticRegression": (LogisticRegression(max_iter=3000, random_state=42,
                                                    class_weight=class_weight), True),
        "SVM": (SVC(kernel="rbf", probability=True, random_state=42,
                     class_weight=class_weight), True),
        "KNeighbors": (KNeighborsClassifier(n_neighbors=9), True),
        "MLP": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800,
                               random_state=42, early_stopping=True), True),
        "NaiveBayes": (GaussianNB(), True),
    }


def make_regressors():
    return {
        "RandomForest": (RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1), False),
        "ExtraTrees": (ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1), False),
        "GradientBoosting": (GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42), False),
        "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=42), False),
        "XGBoost": (xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                      random_state=42, n_jobs=-1), False),
        "LightGBM": (lgb.LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                        random_state=42, n_jobs=-1, verbosity=-1), False),
        "AdaBoost": (AdaBoostRegressor(n_estimators=200, random_state=42), False),
        "Bagging": (BaggingRegressor(n_estimators=100, random_state=42, n_jobs=-1), False),
        "DecisionTree": (DecisionTreeRegressor(max_depth=10, random_state=42), False),
        "Ridge": (Ridge(alpha=1.0, random_state=42), True),
        "ElasticNet": (ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42), True),
        "SVR": (SVR(kernel="rbf"), True),
        "KNeighbors": (KNeighborsRegressor(n_neighbors=9), True),
        "MLP": (MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=800,
                              random_state=42, early_stopping=True), True),
    }
# NOTE: the regressor registry has 14 entries and the classifier registry
# has 13, each spanning tree ensembles, boosting, linear, instance-based,
# and neural-network model families.


def fit_eval_classifier(name, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte, multiclass=False):
    t0 = time.time()
    X_fit = Xtr_s if needs_scaling else Xtr
    X_pred = Xte_s if needs_scaling else Xte
    model.fit(X_fit, ytr)
    pred = model.predict(X_pred)
    elapsed = time.time() - t0
    out = {"train_seconds": round(elapsed, 2)}
    if multiclass:
        out["accuracy"] = float(accuracy_score(yte, pred))
        out["balanced_accuracy"] = float(balanced_accuracy_score(yte, pred))
        out["macro_f1"] = float(f1_score(yte, pred, average="macro", zero_division=0))
        out["macro_precision"] = float(precision_score(yte, pred, average="macro", zero_division=0))
        out["macro_recall"] = float(recall_score(yte, pred, average="macro", zero_division=0))
        out["matthews_corrcoef"] = float(matthews_corrcoef(yte, pred))
    else:
        try:
            prob = model.predict_proba(X_pred)[:, 1]
            auc = float(roc_auc_score(yte, prob))
        except Exception:
            auc = None
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
        out["accuracy"] = float(accuracy_score(yte, pred))
        out["balanced_accuracy"] = float(balanced_accuracy_score(yte, pred))
        out["roc_auc"] = auc
        out["f1"] = float(f1_score(yte, pred, zero_division=0))
        out["precision"] = float(precision_score(yte, pred, zero_division=0))
        out["recall_sensitivity"] = float(recall_score(yte, pred, zero_division=0))
        out["specificity"] = specificity
        out["matthews_corrcoef"] = float(matthews_corrcoef(yte, pred))
    return out


def fit_eval_regressor(name, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte):
    t0 = time.time()
    X_fit = Xtr_s if needs_scaling else Xtr
    X_pred = Xte_s if needs_scaling else Xte
    model.fit(X_fit, ytr)
    pred = model.predict(X_pred)
    elapsed = time.time() - t0
    try:
        mape = float(mean_absolute_percentage_error(yte, pred))
    except Exception:
        mape = None
    return {
        "MAE": float(mean_absolute_error(yte, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
        "R2": float(r2_score(yte, pred)),
        "median_absolute_error": float(median_absolute_error(yte, pred)),
        "MAPE": mape,
        "SMAPE": smape(yte, pred),
        "MSLE": msle(yte, pred),
        "MASE": mase(yte, pred, ytr),
        "max_error": float(max_error(yte, pred)),
        "train_seconds": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Task loaders
# ---------------------------------------------------------------------------

def load_json_task(path, label_key, feature_key="features"):
    with open(path) as f:
        entries = json.load(f)
    rows = []
    for e in entries:
        if e.get(label_key) is None or not e.get("doi"):
            continue
        row = dict(e[feature_key])
        row["_label"] = e[label_key]
        row["_partition"] = e.get("partition")
        row["_name"] = normalize(e["CoRE_name"])
        rows.append(row)
    return pd.DataFrame(rows)


def split_by_partition(df):
    return df[df["_partition"] == "train"], df[df["_partition"] == "val"], df[df["_partition"] == "test"]


def feature_cols(df):
    return [c for c in df.columns if not c.startswith("_")]


def run_classification_task(name, df, published_metrics):
    train, val, test = split_by_partition(df)
    feats = feature_cols(df)
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train["_label"].astype(int).values
    Xval = val[feats].astype(float).fillna(0.0).values
    yval = val["_label"].astype(int).values
    Xtr_full = np.vstack([Xtr, Xval])
    ytr_full = np.concatenate([ytr, yval])
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["_label"].astype(int).values

    scaler = StandardScaler().fit(Xtr_full)
    Xtr_s = scaler.transform(Xtr_full)
    Xte_s = scaler.transform(Xte)

    results = {"task": name, "n_train": len(ytr_full), "n_test": len(yte),
               "n_models": 0, "published_reference": published_metrics, "models": {}}
    for mname, (model, needs_scaling) in make_classifiers().items():
        results["models"][mname] = fit_eval_classifier(
            mname, model, needs_scaling, Xtr_full, ytr_full, Xtr_s, Xte, Xte_s, yte)
    results["n_models"] = len(results["models"])
    return results


def run_regression_task(name, train_path, val_path, test_path, target_col, published_metrics):
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    non_feat = {target_col, "filename", "0", "CoRE_name", "refcode", "name"}
    feats = [c for c in train.columns if c not in non_feat]

    Xtr = pd.concat([train[feats], val[feats]]).astype(float).fillna(0.0).values
    ytr = pd.concat([train[target_col], val[target_col]]).astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[target_col].astype(float).values

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    results = {"task": name, "n_train": len(ytr), "n_test": len(yte),
               "n_models": 0, "published_reference": published_metrics, "models": {}}
    for mname, (model, needs_scaling) in make_regressors().items():
        results["models"][mname] = fit_eval_regressor(
            mname, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte)
    results["n_models"] = len(results["models"])
    return results


def load_water_acid():
    return pd.read_csv(RAW / "water_and_acid" / "features_and_labels.csv")


def load_split(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {normalize(r["MOF_name"]): r["split_0"] for r in rows}


def run_binary_wa_task(name, df, label_col, split_map=None, seed=42, published_metrics=None):
    sub = df[["MOF_name", label_col] + [c for c in df.columns if c not in
             ("MOF_name", "data_set", "water_label", "acid_label", "base_label", "boiling_label")]].copy()
    sub["_name"] = sub["MOF_name"].apply(normalize)
    sub = sub.dropna(subset=[label_col])

    own_split = False
    if split_map:
        sub["_split"] = sub["_name"].map(split_map)
        sub = sub[sub["_split"].isin(["train", "test"])]
        train = sub[sub["_split"] == "train"]
        test = sub[sub["_split"] == "test"]
    else:
        own_split = True
        train, test = train_test_split(sub, test_size=0.2, random_state=seed, stratify=sub[label_col])

    feats = [c for c in sub.columns if c not in ("MOF_name", "_name", "_split", label_col)]
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train[label_col].astype(int).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test[label_col].astype(int).values

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    pos_weight = max(1.0, (ytr == 0).sum() / max(1, (ytr == 1).sum()))
    results = {"task": name, "n_train": len(ytr), "n_test": len(yte), "split_is_our_own": own_split,
               "n_models": 0, "published_reference": published_metrics, "models": {}}
    for mname, (model, needs_scaling) in make_classifiers(class_weight="balanced",
                                                            scale_pos_weight=pos_weight).items():
        results["models"][mname] = fit_eval_classifier(
            mname, model, needs_scaling, Xtr, ytr, Xtr_s, Xte, Xte_s, yte)
    results["n_models"] = len(results["models"])
    return results


def run_multiclass_water_task(df, split_map):
    sub = df.copy()
    sub["_name"] = sub["MOF_name"].apply(normalize)
    sub = sub.dropna(subset=["water_label"])
    sub["_split"] = sub["_name"].map(split_map)
    sub = sub[sub["_split"].isin(["train", "test"])]
    train = sub[sub["_split"] == "train"]
    test = sub[sub["_split"] == "test"]

    feats = [c for c in sub.columns if c not in
             ("MOF_name", "_name", "_split", "data_set", "water_label", "acid_label", "base_label", "boiling_label")]
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train["water_label"].astype(int).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["water_label"].astype(int).values

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    # 0-index labels for XGBoost/LightGBM
    label_map = {v: i for i, v in enumerate(sorted(set(ytr) | set(yte)))}
    inv_map = {i: v for v, i in label_map.items()}
    ytr_enc = np.array([label_map[v] for v in ytr])

    results = {"task": "water_label_4class", "n_train": len(ytr), "n_test": len(yte),
               "n_models": 0,
               "published_reference": {"note": "original paper binarizes; exact scheme not confirmed "
                                                "(ACS access blocked). Reporting native 4-class here."},
               "models": {}}
    for mname, (model, needs_scaling) in make_classifiers(class_weight="balanced").items():
        X_fit = Xtr_s if needs_scaling else Xtr
        X_pred = Xte_s if needs_scaling else Xte
        t0 = time.time()
        if mname in ("XGBoost", "LightGBM"):
            model.fit(X_fit, ytr_enc)
            pred_enc = model.predict(X_pred)
            pred = np.array([inv_map[v] for v in pred_enc])
        else:
            model.fit(X_fit, ytr)
            pred = model.predict(X_pred)
        elapsed = time.time() - t0
        results["models"][mname] = {
            "accuracy": float(accuracy_score(yte, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
            "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
            "macro_precision": float(precision_score(yte, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(yte, pred, average="macro", zero_division=0)),
            "matthews_corrcoef": float(matthews_corrcoef(yte, pred)),
            "train_seconds": round(elapsed, 2),
        }
    results["n_models"] = len(results["models"])
    return results


def main():
    all_results = []

    print("=== Task 1: solvent-removal stability (binary) ===")
    sd = load_json_task(
        RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json",
        "assigned_solvent_removal_stability",
    )
    r1 = run_classification_task(
        "solvent_removal_stability", sd,
        published_metrics={"model": "single ANN (Nandy et al. 2022)", "test_accuracy": 0.76, "test_roc_auc": 0.79},
    )
    all_results.append(r1)
    print(json.dumps(r1, indent=2))

    print("\n=== Task 2: thermal decomposition temperature (regression) ===")
    tdir = RAW / "zenodo_scidata" / "extracted" / "SciData" / "models" / "thermal"
    r2 = run_regression_task(
        "thermal_decomposition_temperature", tdir / "train.csv", tdir / "val.csv", tdir / "test.csv",
        target_col="T",
        published_metrics={"model": "single ANN (Nandy et al. 2022)", "test_MAE_C": 47.0, "blind_test_MAE_C": 55.0},
    )
    all_results.append(r2)
    print(json.dumps(r2, indent=2))

    print("\n=== Task 3: water stability (4-class ordinal) ===")
    wa = load_water_acid()
    water_split = load_split(RAW / "water_and_acid" / "split_water_label.csv")
    r3 = run_multiclass_water_task(wa, water_split)
    all_results.append(r3)
    print(json.dumps(r3, indent=2))

    print("\n=== Task 4: acid stability (binary, official split) ===")
    acid_split = load_split(RAW / "water_and_acid" / "split_acid_label.csv")
    r4 = run_binary_wa_task(
        "acid_label", wa, "acid_label", split_map=acid_split,
        published_metrics={"model": "single decision-tree (max_depth=5)", "test_roc_auc": 0.8117,
                            "test_accuracy": 0.6944, "note": "train_roc_auc was 0.978 -- overfitting"},
    )
    all_results.append(r4)
    print(json.dumps(r4, indent=2))

    for label_col in ["base_label", "boiling_label"]:
        print(f"\n=== Task: {label_col} (binary, OUR OWN 80/20 stratified split -- no official split published) ===")
        r = run_binary_wa_task(label_col, wa, label_col, split_map=None,
                                published_metrics={"note": "no model/metrics for this label found in the public "
                                                            "MOFSimplify release; no prior baseline to compare against"})
        all_results.append(r)
        print(json.dumps(r, indent=2))

    out_path = PROCESSED / "baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {out_path}")
    for r in all_results:
        print(f"{r['task']}: {r['n_models']} models")


if __name__ == "__main__":
    main()
