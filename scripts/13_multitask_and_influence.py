import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_absolute_error, r2_score, accuracy_score, roc_auc_score,
    balanced_accuracy_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
FEAT = pd.read_csv(BASE / "data/processed/unified_feature_table.csv", low_memory=False)
JOIN = pd.read_csv(BASE / "data/processed/master_join_table.csv", low_memory=False)

feature_cols = [c for c in FEAT.columns if c not in (
    "MOF_name", "has_solvent", "solvent_label", "solvent_doi", "solvent_partition",
    "has_thermal", "thermal_Tdecomp", "thermal_doi", "thermal_partition",
    "has_water_acid", "wa_data_set", "water_label", "acid_label", "base_label",
    "boiling_label",
)]

merged = FEAT.merge(JOIN[["MOF_name", "solvent_label", "thermal_Tdecomp"]],
                     on="MOF_name", suffixes=("", "_j"))
overlap = merged[merged["solvent_label"].notna() & merged["thermal_Tdecomp"].notna()].copy()
X_all = overlap[feature_cols].astype(float).fillna(0.0).values
y_solv = overlap["solvent_label"].astype(int).values
y_therm = overlap["thermal_Tdecomp"].astype(float).values

print(f"Solvent x thermal overlap rows: {len(overlap)}")

rng = np.random.RandomState(42)

# ---------------------------------------------------------------------------
# 1. Multi-task joint-training ablation
# ---------------------------------------------------------------------------

def run_multitask_trial(seed):
    idx_train, idx_test = train_test_split(
        np.arange(len(overlap)), test_size=0.2, random_state=seed)
    Xtr, Xte = X_all[idx_train], X_all[idx_test]
    ys_tr, ys_te = y_solv[idx_train], y_solv[idx_test]
    yt_tr, yt_te = y_therm[idx_train], y_therm[idx_test]

    # Single-task baselines
    st_solv = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=8)
    st_solv.fit(Xtr, ys_tr)
    p_solv = st_solv.predict_proba(Xte)[:, 1]
    acc_st = accuracy_score(ys_te, (p_solv >= 0.5).astype(int))
    auc_st = roc_auc_score(ys_te, p_solv)

    st_therm = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=8)
    st_therm.fit(Xtr, yt_tr)
    pred_therm_st = st_therm.predict(Xte)
    mae_st = mean_absolute_error(yt_te, pred_therm_st)
    r2_st = r2_score(yt_te, pred_therm_st)

    # Multi-task: single RandomForestRegressor jointly predicting [solvent (0/1), thermal (scaled)]
    therm_scale = yt_tr.std() if yt_tr.std() > 0 else 1.0
    Y_mt_train = np.column_stack([ys_tr.astype(float), yt_tr / therm_scale])
    mt_model = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=8)
    mt_model.fit(Xtr, Y_mt_train)
    pred_mt = mt_model.predict(Xte)
    p_solv_mt = pred_mt[:, 0]
    pred_therm_mt = pred_mt[:, 1] * therm_scale
    acc_mt = accuracy_score(ys_te, (p_solv_mt >= 0.5).astype(int))
    auc_mt = roc_auc_score(ys_te, p_solv_mt)
    mae_mt = mean_absolute_error(yt_te, pred_therm_mt)
    r2_mt = r2_score(yt_te, pred_therm_mt)

    return dict(acc_st=acc_st, auc_st=auc_st, mae_st=mae_st, r2_st=r2_st,
                acc_mt=acc_mt, auc_mt=auc_mt, mae_mt=mae_mt, r2_mt=r2_mt)


trials = [run_multitask_trial(seed) for seed in range(20)]
mt_summary = {k: dict(mean=float(np.mean([t[k] for t in trials])),
                       std=float(np.std([t[k] for t in trials])))
              for k in trials[0]}
print("Multi-task vs single-task (20 seeds, mean +/- sd):")
for k, v in mt_summary.items():
    print(f"  {k}: {v['mean']:.4f} +/- {v['std']:.4f}")

# ---------------------------------------------------------------------------
# 2. Training-data leverage/influence cleaning (thermal decomposition task)
# ---------------------------------------------------------------------------

therm_all = merged[merged["thermal_Tdecomp"].notna()].copy()
X_therm = therm_all[feature_cols].astype(float).fillna(0.0).values
y_therm_all = therm_all["thermal_Tdecomp"].astype(float).values

pca = PCA(n_components=10, random_state=42)
Z = pca.fit_transform(X_therm)
lin = LinearRegression().fit(Z, y_therm_all)
resid = y_therm_all - lin.predict(Z)
n, p = Z.shape[0], Z.shape[1] + 1
Zd = np.column_stack([np.ones(n), Z])
H = Zd @ np.linalg.pinv(Zd.T @ Zd) @ Zd.T
h = np.clip(np.diag(H), 1e-12, 1 - 1e-12)
mse = np.sum(resid ** 2) / (n - p)
cooks_d = (resid ** 2 / (p * mse)) * (h / (1 - h) ** 2)

therm_all["cooks_d"] = cooks_d
flagged_frac = 0.01
n_flag = max(1, int(np.ceil(flagged_frac * n)))
flagged_idx = np.argsort(cooks_d)[::-1][:n_flag]
flagged_names = therm_all.iloc[flagged_idx]["MOF_name"].tolist()

Xtr_full, Xte_full, ytr_full, yte_full, idx_tr, idx_te = train_test_split(
    X_therm, y_therm_all, np.arange(n), test_size=0.2, random_state=42)

model_with = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=8)
model_with.fit(Xtr_full, ytr_full)
mae_with = mean_absolute_error(yte_full, model_with.predict(Xte_full))
r2_with = r2_score(yte_full, model_with.predict(Xte_full))

flagged_set = set(flagged_idx.tolist())
keep_mask = np.array([i not in flagged_set for i in idx_tr])
Xtr_clean, ytr_clean = Xtr_full[keep_mask], ytr_full[keep_mask]
n_removed_from_train = (~keep_mask).sum()

model_without = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=8)
model_without.fit(Xtr_clean, ytr_clean)
mae_without = mean_absolute_error(yte_full, model_without.predict(Xte_full))
r2_without = r2_score(yte_full, model_without.predict(Xte_full))

influence_summary = dict(
    n_total=int(n),
    n_flagged_top1pct=int(n_flag),
    n_flagged_in_training_fold=int(n_removed_from_train),
    mae_with_flagged=float(mae_with),
    r2_with_flagged=float(r2_with),
    mae_without_flagged=float(mae_without),
    r2_without_flagged=float(r2_without),
    top5_flagged_mof_names=flagged_names[:5],
)
print("\nInfluence-cleaning result (thermal decomposition):")
for k, v in influence_summary.items():
    print(f"  {k}: {v}")

out = dict(multitask_ablation=mt_summary, influence_cleaning=influence_summary)
out_path = BASE / "data/processed/multitask_and_influence_results.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWritten: {out_path}")
