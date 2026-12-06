import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, roc_auc_score, mean_absolute_error, mean_squared_error, matthews_corrcoef,
)

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"

SUFFIX_RE = re.compile(r"_(clean|manual|ion_b|SL|charged)$")
RNG = np.random.default_rng(42)
N_BOOT = 2000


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


def normalize(name):
    return SUFFIX_RE.sub("", name.strip())


def ci95(values):
    arr = np.array(values)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


# ---------------------------------------------------------------------------
# Champion model: RandomForest, chosen because it placed within 1.5 points
# of the best model (by the task's primary metric) on both solvent-removal
# and thermal decomposition in the baseline benchmark, rather than the
# literal single best on either (ExtraTrees edged it out on both), and
# because it is a standard, interpretable ensemble choice.
# ---------------------------------------------------------------------------

def solvent_bootstrap():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json") as f:
        entries = json.load(f)
    rows = []
    for e in entries:
        if e.get("assigned_solvent_removal_stability") is None or not e.get("doi"):
            continue
        row = dict(e["features"])
        row["_label"] = e["assigned_solvent_removal_stability"]
        row["_partition"] = e.get("partition")
        row["_doi"] = e["doi"]
        rows.append(row)
    df = pd.DataFrame(rows)
    feats = [c for c in df.columns if not c.startswith("_")]

    train = df[df["_partition"].isin(["train", "val"])]
    test = df[df["_partition"] == "test"].reset_index(drop=True)

    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train["_label"].astype(int).values
    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)

    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["_label"].astype(int).values
    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:, 1]

    point_acc = accuracy_score(yte, pred)
    point_auc = roc_auc_score(yte, prob)
    point_mcc = matthews_corrcoef(yte, pred)

    n = len(test)
    doi_to_idx = test.groupby("_doi").indices
    doi_list = list(doi_to_idx.keys())
    n_dois = len(doi_list)

    naive_acc, naive_auc, naive_mcc = [], [], []
    cluster_acc, cluster_auc, cluster_mcc = [], [], []

    for _ in range(N_BOOT):
        # naive row-level resample: ignores that rows share source papers
        idx_naive = RNG.integers(0, n, size=n)
        naive_acc.append(accuracy_score(yte[idx_naive], pred[idx_naive]))
        naive_mcc.append(matthews_corrcoef(yte[idx_naive], pred[idx_naive]))
        try:
            naive_auc.append(roc_auc_score(yte[idx_naive], prob[idx_naive]))
        except ValueError:
            pass

        # source-level cluster bootstrap: resample DOIs with replacement,
        # take ALL rows belonging to each resampled DOI
        sampled_dois = RNG.choice(doi_list, size=n_dois, replace=True)
        idx_cluster = np.concatenate([doi_to_idx[d] for d in sampled_dois])
        cluster_acc.append(accuracy_score(yte[idx_cluster], pred[idx_cluster]))
        cluster_mcc.append(matthews_corrcoef(yte[idx_cluster], pred[idx_cluster]))
        try:
            cluster_auc.append(roc_auc_score(yte[idx_cluster], prob[idx_cluster]))
        except ValueError:
            pass

    naive_acc_ci = ci95(naive_acc)
    cluster_acc_ci = ci95(cluster_acc)
    naive_auc_ci = ci95(naive_auc)
    cluster_auc_ci = ci95(cluster_auc)
    naive_mcc_ci = ci95(naive_mcc)
    cluster_mcc_ci = ci95(cluster_mcc)

    return {
        "task": "solvent_removal_stability",
        "n_test_rows": n,
        "n_distinct_test_sources": n_dois,
        "rows_per_source_mean": round(n / n_dois, 2),
        "point_accuracy": float(point_acc),
        "point_roc_auc": float(point_auc),
        "point_mcc": float(point_mcc),
        "naive_row_level_bootstrap": {
            "accuracy_95ci": naive_acc_ci,
            "accuracy_ci_width": round(naive_acc_ci[1] - naive_acc_ci[0], 4),
            "roc_auc_95ci": naive_auc_ci,
            "roc_auc_ci_width": round(naive_auc_ci[1] - naive_auc_ci[0], 4),
            "mcc_95ci": naive_mcc_ci,
            "mcc_ci_width": round(naive_mcc_ci[1] - naive_mcc_ci[0], 4),
        },
        "source_level_cluster_bootstrap": {
            "accuracy_95ci": cluster_acc_ci,
            "accuracy_ci_width": round(cluster_acc_ci[1] - cluster_acc_ci[0], 4),
            "roc_auc_95ci": cluster_auc_ci,
            "roc_auc_ci_width": round(cluster_auc_ci[1] - cluster_auc_ci[0], 4),
            "mcc_95ci": cluster_mcc_ci,
            "mcc_ci_width": round(cluster_mcc_ci[1] - cluster_mcc_ci[0], 4),
        },
        "ci_width_inflation_factor_accuracy": round(
            (cluster_acc_ci[1] - cluster_acc_ci[0]) / max(1e-9, naive_acc_ci[1] - naive_acc_ci[0]), 2),
        "ci_width_inflation_factor_roc_auc": round(
            (cluster_auc_ci[1] - cluster_auc_ci[0]) / max(1e-9, naive_auc_ci[1] - naive_auc_ci[0]), 2),
        "ci_width_inflation_factor_mcc": round(
            (cluster_mcc_ci[1] - cluster_mcc_ci[0]) / max(1e-9, naive_mcc_ci[1] - naive_mcc_ci[0]), 2),
    }


def thermal_bootstrap():
    tdir = RAW / "zenodo_scidata" / "extracted" / "SciData" / "models" / "thermal"
    train = pd.read_csv(tdir / "train.csv")
    val = pd.read_csv(tdir / "val.csv")
    test = pd.read_csv(tdir / "test.csv")

    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "thermal" / "thermal_stability.json") as f:
        entries = json.load(f)
    doi_lookup = {normalize(e["CoRE_name"]): e.get("doi") for e in entries}

    test = test.copy()
    test["_name"] = test["CoRE_name"].apply(normalize)
    test["_doi"] = test["_name"].map(doi_lookup)
    missing = test["_doi"].isna().sum()
    test = test.dropna(subset=["_doi"]).reset_index(drop=True)

    non_feat = {"T", "filename", "0", "CoRE_name", "refcode", "name", "_name", "_doi"}
    feats = [c for c in train.columns if c not in non_feat]

    Xtr = pd.concat([train[feats], val[feats]]).astype(float).fillna(0.0).values
    ytr = pd.concat([train["T"], val["T"]]).astype(float).values
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)

    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["T"].astype(float).values
    pred = model.predict(Xte)

    point_mae = mean_absolute_error(yte, pred)
    point_rmse = np.sqrt(mean_squared_error(yte, pred))
    point_smape = smape(yte, pred)
    point_msle = msle(yte, pred)
    point_mase = mase(yte, pred, ytr)

    n = len(test)
    doi_to_idx = test.groupby("_doi").indices
    doi_list = list(doi_to_idx.keys())
    n_dois = len(doi_list)

    naive_mae, cluster_mae = [], []
    naive_rmse, cluster_rmse = [], []
    for _ in range(N_BOOT):
        idx_naive = RNG.integers(0, n, size=n)
        naive_mae.append(mean_absolute_error(yte[idx_naive], pred[idx_naive]))
        naive_rmse.append(np.sqrt(mean_squared_error(yte[idx_naive], pred[idx_naive])))

        sampled_dois = RNG.choice(doi_list, size=n_dois, replace=True)
        idx_cluster = np.concatenate([doi_to_idx[d] for d in sampled_dois])
        cluster_mae.append(mean_absolute_error(yte[idx_cluster], pred[idx_cluster]))
        cluster_rmse.append(np.sqrt(mean_squared_error(yte[idx_cluster], pred[idx_cluster])))

    naive_ci = ci95(naive_mae)
    cluster_ci = ci95(cluster_mae)
    naive_rmse_ci = ci95(naive_rmse)
    cluster_rmse_ci = ci95(cluster_rmse)

    return {
        "task": "thermal_decomposition_temperature",
        "n_test_rows": n,
        "n_test_rows_missing_doi_excluded": int(missing),
        "n_distinct_test_sources": n_dois,
        "rows_per_source_mean": round(n / n_dois, 2),
        "point_MAE": float(point_mae),
        "point_RMSE": float(point_rmse),
        "point_SMAPE": point_smape,
        "point_MSLE": point_msle,
        "point_MASE": point_mase,
        "naive_row_level_bootstrap": {
            "MAE_95ci": naive_ci,
            "MAE_ci_width": round(naive_ci[1] - naive_ci[0], 3),
            "RMSE_95ci": naive_rmse_ci,
            "RMSE_ci_width": round(naive_rmse_ci[1] - naive_rmse_ci[0], 3),
        },
        "source_level_cluster_bootstrap": {
            "MAE_95ci": cluster_ci,
            "MAE_ci_width": round(cluster_ci[1] - cluster_ci[0], 3),
            "RMSE_95ci": cluster_rmse_ci,
            "RMSE_ci_width": round(cluster_rmse_ci[1] - cluster_rmse_ci[0], 3),
        },
        "ci_width_inflation_factor_MAE": round(
            (cluster_ci[1] - cluster_ci[0]) / max(1e-9, naive_ci[1] - naive_ci[0]), 2),
        "ci_width_inflation_factor_RMSE": round(
            (cluster_rmse_ci[1] - cluster_rmse_ci[0]) / max(1e-9, naive_rmse_ci[1] - naive_rmse_ci[0]), 2),
    }


def main():
    print(f"Running {N_BOOT} bootstrap resamples per task/method...")
    r1 = solvent_bootstrap()
    print(json.dumps(r1, indent=2))
    r2 = thermal_bootstrap()
    print(json.dumps(r2, indent=2))

    out = {"n_bootstrap": N_BOOT, "champion_model": "RandomForest (n_estimators=300)",
           "solvent_removal_stability": r1, "thermal_decomposition_temperature": r2}
    out_path = PROCESSED / "cluster_bootstrap_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
