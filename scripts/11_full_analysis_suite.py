import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.inspection import partial_dependence
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
    mean_absolute_error, r2_score, matthews_corrcoef,
)
from SALib.sample import saltelli
from SALib.analyze import sobol

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
RNG_SEED = 42

GEO_COLS = {"Di", "Df", "Dif", "rho", "POAV", "POAV_vol_frac", "PONAV",
            "PONAV_vol_frac", "GPOV", "VPOV", "GSA", "VSA", "GPONAV", "GPOAV"}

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
LANTHANIDES = {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}


def derive_metal_group(z):
    if z is None:
        return "other"
    sym = Z_TO_SYMBOL.get(z)
    if sym in LANTHANIDES:
        return "lanthanide"
    if sym is not None and (21 <= z <= 30 or 39 <= z <= 48 or 72 <= z <= 80):
        return "transition_metal"
    return "other"


def load_solvent():
    path = (RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal"
            / "solvent_removal_stability.json")
    with open(path) as f:
        entries = json.load(f)
    rows = []
    for e in entries:
        if e.get("assigned_solvent_removal_stability") is None or not e.get("doi"):
            continue
        row = dict(e["features"])
        row["_label"] = e["assigned_solvent_removal_stability"]
        row["_partition"] = e.get("partition")
        row["_name"] = e["CoRE_name"]
        row["_doi"] = e["doi"]
        rows.append(row)
    df = pd.DataFrame(rows)
    feats = [c for c in df.columns if not c.startswith("_")]
    train = df[df["_partition"].isin(["train", "val"])]
    test = df[df["_partition"] == "test"]
    Xtr = train[feats].astype(float).fillna(0.0).values
    ytr = train["_label"].astype(int).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["_label"].astype(int).values
    return dict(feats=feats, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
                train_df=train, test_df=test, kind="classification")


def load_thermal():
    tdir = RAW / "zenodo_scidata" / "extracted" / "SciData" / "models" / "thermal"
    train = pd.read_csv(tdir / "train.csv")
    val = pd.read_csv(tdir / "val.csv")
    test = pd.read_csv(tdir / "test.csv")
    non_feat = {"T", "filename", "0", "CoRE_name", "refcode", "name"}
    feats = [c for c in train.columns if c not in non_feat]
    train_full = pd.concat([train, val], ignore_index=True)
    Xtr = train_full[feats].astype(float).fillna(0.0).values
    ytr = train_full["T"].astype(float).values
    Xte = test[feats].astype(float).fillna(0.0).values
    yte = test["T"].astype(float).values
    train_full = train_full.copy()
    test = test.copy()
    if "filename" in train_full.columns:
        train_full["_name"] = train_full["filename"]
        test["_name"] = test["filename"]
    return dict(feats=feats, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
                train_df=train_full, test_df=test, kind="regression")


def champion(kind):
    if kind == "classification":
        return RandomForestClassifier(n_estimators=300, random_state=RNG_SEED, n_jobs=-1)
    return RandomForestRegressor(n_estimators=300, random_state=RNG_SEED, n_jobs=-1)


def eval_model(kind, model, Xte, yte):
    pred = model.predict(Xte)
    if kind == "classification":
        prob = model.predict_proba(Xte)[:, 1]
        return {"accuracy": float(accuracy_score(yte, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
                "roc_auc": float(roc_auc_score(yte, prob)),
                "f1": float(f1_score(yte, pred, zero_division=0)),
                "mcc": float(matthews_corrcoef(yte, pred))}
    return {"MAE": float(mean_absolute_error(yte, pred)),
            "R2": float(r2_score(yte, pred))}


def sensitivity_analysis(task_name, d, top_k=8):
    model = champion(d["kind"]).fit(d["Xtr"], d["ytr"])
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:top_k]
    top_feats = [d["feats"][i] for i in top_idx]

    stds = d["Xtr"].std(axis=0)
    local = {}
    base_pred = model.predict(d["Xte"]) if d["kind"] == "regression" else model.predict_proba(d["Xte"])[:, 1]
    for i in top_idx:
        eps = stds[i] * 0.01 if stds[i] > 0 else 1e-6
        Xp = d["Xte"].copy()
        Xp[:, i] += eps
        pred_p = model.predict(Xp) if d["kind"] == "regression" else model.predict_proba(Xp)[:, 1]
        local[d["feats"][i]] = {
            "mean_abs_sensitivity": float(np.mean(np.abs((pred_p - base_pred) / eps))),
            "eps": float(eps),
        }

    bounds = []
    for i in top_idx:
        lo, hi = np.percentile(d["Xtr"][:, i], [1, 99])
        if hi <= lo:
            hi = lo + 1e-6
        bounds.append([float(lo), float(hi)])
    problem = {"num_vars": top_k, "names": top_feats, "bounds": bounds}
    median_row = np.median(d["Xtr"], axis=0)

    param_values = saltelli.sample(problem, 1024, calc_second_order=True)
    X_eval = np.tile(median_row, (param_values.shape[0], 1))
    for j, i in enumerate(top_idx):
        X_eval[:, i] = param_values[:, j]
    Y = model.predict(X_eval) if d["kind"] == "regression" else model.predict_proba(X_eval)[:, 1]
    Si = sobol.analyze(problem, Y, calc_second_order=True, print_to_console=False)

    sobol_out = {
        feat: {"S1": float(Si["S1"][k]), "S1_conf": float(Si["S1_conf"][k]),
               "ST": float(Si["ST"][k]), "ST_conf": float(Si["ST_conf"][k])}
        for k, feat in enumerate(top_feats)
    }
    return {"task": task_name, "top_features": top_feats,
            "local_perturbation": local, "sobol": sobol_out,
            "n_evaluations": int(param_values.shape[0])}


def feature_ablation(task_name, d):
    geo_idx = [i for i, f in enumerate(d["feats"]) if f in GEO_COLS]
    rac_idx = [i for i, f in enumerate(d["feats"]) if f not in GEO_COLS]
    out = {}
    for name, idx in [("geometric_only", geo_idx), ("RAC_only", rac_idx), ("combined", list(range(len(d["feats"]))))]:
        model = champion(d["kind"]).fit(d["Xtr"][:, idx], d["ytr"])
        out[name] = {"n_features": len(idx), **eval_model(d["kind"], model, d["Xte"][:, idx], d["yte"])}
    return {"task": task_name, "ablation": out}


def partial_dependence_curves(task_name, d, top_k=3):
    model = champion(d["kind"]).fit(d["Xtr"], d["ytr"])
    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:top_k]
    out = {}
    for i in top_idx:
        feat = d["feats"][i]
        pd_result = partial_dependence(model, d["Xtr"], [i], kind="average", grid_resolution=30)
        grid = pd_result["grid_values"][0].tolist()
        avg = pd_result["average"][0].tolist()
        out[feat] = {"grid": grid, "average": avg}
    return {"task": task_name, "top_features": [d["feats"][i] for i in top_idx], "pdp": out}


def uq_analysis(task_name, d, n_bins=10):
    model = champion(d["kind"]).fit(d["Xtr"], d["ytr"])
    if d["kind"] == "regression":
        tree_preds = np.array([t.predict(d["Xte"]) for t in model.estimators_])
    else:
        tree_preds = np.array([t.predict_proba(d["Xte"])[:, 1] for t in model.estimators_])
    point_pred = tree_preds.mean(axis=0)
    uncertainty = tree_preds.std(axis=0)
    error = np.abs(point_pred - d["yte"])

    order = np.argsort(uncertainty)
    bins = np.array_split(order, n_bins)
    calib = []
    for b in bins:
        calib.append({"mean_uncertainty": float(uncertainty[b].mean()),
                       "mean_abs_error": float(error[b].mean()),
                       "n": int(len(b))})
    aleatoric_floor = calib[0]["mean_abs_error"]
    spearman_rho = float(pd.Series(uncertainty).corr(pd.Series(error), method="spearman"))
    return {"task": task_name, "calibration_by_decile": calib,
            "aleatoric_floor_proxy": aleatoric_floor,
            "spearman_uncertainty_vs_error": spearman_rho}


def representation_analysis(task_name, d):
    X_all = np.vstack([d["Xtr"], d["Xte"]])
    scaler = StandardScaler().fit(X_all)
    X_s = scaler.transform(X_all)
    pca = PCA(n_components=5).fit(X_s)
    pcs = pca.transform(X_s)[:, :2]
    explained = pca.explained_variance_ratio_[:5].tolist()

    rng = np.random.RandomState(RNG_SEED)
    n_sub = min(1500, X_s.shape[0])
    sub_idx = rng.choice(X_s.shape[0], size=n_sub, replace=False)
    tsne = TSNE(n_components=2, perplexity=30, random_state=RNG_SEED, init="pca")
    tsne_coords = tsne.fit_transform(X_s[sub_idx])

    if d["kind"] == "classification":
        labels_all = np.concatenate([d["ytr"], d["yte"]])
    else:
        y_all = np.concatenate([d["ytr"], d["yte"]])
        labels_all = pd.qcut(y_all, 4, labels=False, duplicates="drop")

    return {"task": task_name,
            "pca_explained_variance_ratio": explained,
            "pca_xy": pcs.tolist(), "labels_all": labels_all.tolist(),
            "tsne_xy": tsne_coords.tolist(), "tsne_subsample_idx": sub_idx.tolist(),
            "tsne_labels": labels_all[sub_idx].tolist()}


def learning_curve(task_name, d, fractions=(0.1, 0.25, 0.5, 0.75, 1.0), n_repeats=3):
    n = d["Xtr"].shape[0]
    out = []
    for frac in fractions:
        size = max(10, int(n * frac))
        metrics_runs, times_runs = [], []
        for rep in range(n_repeats):
            rng = np.random.RandomState(RNG_SEED + rep)
            idx = rng.choice(n, size=size, replace=False)
            model = champion(d["kind"])
            t0 = time.time()
            model.fit(d["Xtr"][idx], d["ytr"][idx])
            dt = time.time() - t0
            m = eval_model(d["kind"], model, d["Xte"], d["yte"])
            key = "roc_auc" if d["kind"] == "classification" else "MAE"
            metrics_runs.append(m[key])
            times_runs.append(dt)
        out.append({"train_size": size, "fraction": frac,
                     "metric_mean": float(np.mean(metrics_runs)),
                     "metric_std": float(np.std(metrics_runs)),
                     "train_seconds_mean": float(np.mean(times_runs))})
    return {"task": task_name, "metric_name": "roc_auc" if d["kind"] == "classification" else "MAE",
            "curve": out}


def noise_robustness(task_name, d, sigmas=(0.0, 0.05, 0.1, 0.2, 0.5)):
    model = champion(d["kind"]).fit(d["Xtr"], d["ytr"])
    importances = model.feature_importances_
    top_i = int(np.argmax(importances))
    top_feat = d["feats"][top_i]
    feat_std = d["Xtr"][:, top_i].std()
    rng = np.random.RandomState(RNG_SEED)
    out = []
    for s in sigmas:
        Xp = d["Xte"].copy()
        if s > 0:
            Xp[:, top_i] = Xp[:, top_i] + rng.normal(0, s * feat_std, size=Xp.shape[0])
        m = eval_model(d["kind"], model, Xp, d["yte"])
        key = "roc_auc" if d["kind"] == "classification" else "MAE"
        out.append({"sigma_frac_of_std": s, "metric": m[key]})
    return {"task": task_name, "perturbed_feature": top_feat,
            "metric_name": "roc_auc" if d["kind"] == "classification" else "MAE", "curve": out}


def leakage_audit(task_name, d):
    train_names = set(d["train_df"]["_name"].apply(str)) if "_name" in d["train_df"].columns else None
    exact_overlap = None
    if train_names is not None and "_name" in d["test_df"].columns:
        test_names = set(d["test_df"]["_name"].apply(str))
        exact_overlap = len(train_names & test_names)

    tr_round = np.round(d["Xtr"], 6)
    te_round = np.round(d["Xte"], 6)
    tr_set = {tuple(row) for row in tr_round}
    dup_count = sum(1 for row in te_round if tuple(row) in tr_set)

    doi_overlap = None
    if "_doi" in d["train_df"].columns and "_doi" in d["test_df"].columns:
        doi_overlap = len(set(d["train_df"]["_doi"]) & set(d["test_df"]["_doi"]))

    return {"task": task_name,
            "exact_identifier_overlap_train_test": exact_overlap,
            "exact_feature_vector_duplicate_count_test_in_train": int(dup_count),
            "n_test": int(d["Xte"].shape[0]),
            "source_doi_overlap_train_test": doi_overlap}


def slice_analysis(task_name, d):
    di_idx = d["feats"].index("Di")
    model = champion(d["kind"]).fit(d["Xtr"], d["ytr"])
    pred = model.predict(d["Xte"])
    di_test = d["Xte"][:, di_idx]
    terciles = np.percentile(di_test, [33.33, 66.67])
    bins = np.digitize(di_test, terciles)
    out = []
    for b, name in zip([0, 1, 2], ["low_Di", "mid_Di", "high_Di"]):
        mask = bins == b
        if mask.sum() == 0:
            continue
        yte_b, pred_b = d["yte"][mask], pred[mask]
        if d["kind"] == "classification":
            prob_b = model.predict_proba(d["Xte"][mask])[:, 1]
            try:
                auc = float(roc_auc_score(yte_b, prob_b)) if len(set(yte_b)) > 1 else None
            except Exception:
                auc = None
            out.append({"slice": name, "n": int(mask.sum()),
                        "accuracy": float(accuracy_score(yte_b, pred_b)), "roc_auc": auc})
        else:
            out.append({"slice": name, "n": int(mask.sum()),
                        "MAE": float(mean_absolute_error(yte_b, pred_b))})
    return {"task": task_name, "slice_variable": "Di (largest included pore diameter)", "slices": out}


def failure_mode_analysis(task_name, d, n_worst=10):
    model = champion(d["kind"]).fit(d["Xtr"], d["ytr"])
    names = d["test_df"]["_name"].tolist() if "_name" in d["test_df"].columns else list(range(len(d["yte"])))
    if d["kind"] == "regression":
        pred = model.predict(d["Xte"])
        resid = pred - d["yte"]
        order = np.argsort(-np.abs(resid))[:n_worst]
        worst = [{"name": str(names[i]), "true": float(d["yte"][i]), "pred": float(pred[i]),
                  "abs_residual": float(abs(resid[i]))} for i in order]
    else:
        prob = model.predict_proba(d["Xte"])[:, 1]
        pred = (prob >= 0.5).astype(int)
        wrong = np.where(pred != d["yte"])[0]
        conf_wrong = wrong[np.argsort(-np.abs(prob[wrong] - 0.5))][:n_worst]
        worst = [{"name": str(names[i]), "true_label": int(d["yte"][i]), "predicted_prob": float(prob[i])}
                 for i in conf_wrong]
    return {"task": task_name, "worst_cases": worst}


def bias_variance_decomposition(task_name, d, n_refits=25):
    n = d["Xtr"].shape[0]
    rng = np.random.RandomState(RNG_SEED)
    preds = np.zeros((n_refits, d["Xte"].shape[0]))
    for r in range(n_refits):
        idx = rng.choice(n, size=n, replace=True)
        model = champion(d["kind"]).fit(d["Xtr"][idx], d["ytr"][idx])
        if d["kind"] == "regression":
            preds[r] = model.predict(d["Xte"])
        else:
            preds[r] = model.predict_proba(d["Xte"])[:, 1]

    mean_pred = preds.mean(axis=0)
    variance = preds.var(axis=0).mean()
    bias_sq = ((mean_pred - d["yte"]) ** 2).mean()

    out = {"task": task_name, "overall": {"bias_sq": float(bias_sq), "variance": float(variance),
                                           "bias_to_variance_ratio": float(bias_sq / variance) if variance > 0 else None}}

    if "mc-Z-0-all" in d["feats"]:
        z_idx = d["feats"].index("mc-Z-0-all")
        zs = [int(round(math.sqrt(v))) if v and v > 0 else None for v in d["Xte"][:, z_idx]]
        groups = np.array([derive_metal_group(z) for z in zs])
        strat = {}
        for g in ["lanthanide", "transition_metal"]:
            mask = groups == g
            if mask.sum() < 5:
                continue
            bsq = float(((mean_pred[mask] - d["yte"][mask]) ** 2).mean())
            var = float(preds[:, mask].var(axis=0).mean())
            strat[g] = {"n": int(mask.sum()), "bias_sq": bsq, "variance": var}
        out["by_metal_group"] = strat
    return out


def main():
    results = {}
    tasks = {"solvent_removal_stability": load_solvent(),
             "thermal_decomposition_temperature": load_thermal()}

    for name, d in tasks.items():
        print(f"\n=== {name} ===")
        results.setdefault("sensitivity", {})[name] = sensitivity_analysis(name, d)
        results.setdefault("ablation", {})[name] = feature_ablation(name, d)
        results.setdefault("pdp", {})[name] = partial_dependence_curves(name, d)
        results.setdefault("uq", {})[name] = uq_analysis(name, d)
        results.setdefault("representation", {})[name] = representation_analysis(name, d)
        results.setdefault("learning_curve", {})[name] = learning_curve(name, d)
        results.setdefault("robustness", {})[name] = noise_robustness(name, d)
        results.setdefault("leakage", {})[name] = leakage_audit(name, d)
        results.setdefault("slice", {})[name] = slice_analysis(name, d)
        results.setdefault("failure_mode", {})[name] = failure_mode_analysis(name, d)
        results.setdefault("bias_variance", {})[name] = bias_variance_decomposition(name, d)

    out_path = PROCESSED / "full_analysis_suite_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
