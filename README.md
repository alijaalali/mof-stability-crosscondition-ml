# Cross-condition transfer and statistical robustness of ML models for MOF stability

Scripts used to harmonize three public metal-organic framework (MOF)
stability datasets, benchmark multiple model families against their
published single-model baselines, test cross-condition transfer, and
quantify extrapolation failure to an unseen metal.

See `data/sources.md` for exactly where to obtain the raw input data (not
redistributed here) and how to lay it out under `data/raw/`.

## Pipeline order

1. `01_harmonize_datasets.py` -- normalizes MOF structural identifiers
   across the three raw sources and builds the master join table
   (`data/processed/master_join_table.csv`) with per-task overlap counts.
2. `02_build_unified_features.py` -- builds the unified 145-feature table
   across all sources (`data/processed/unified_feature_table.csv`) and the
   pairwise/triple overlap-extraction tables used for cross-condition
   transfer testing.
3. `03_baseline_benchmark.py` -- trains thirteen classifier families and
   fourteen regressor families per task, using each task's published
   train/test partition where one exists, and reports the full metric
   battery (accuracy, balanced accuracy, ROC-AUC, F1, precision, recall,
   specificity, MCC for classification; MAE, RMSE, median absolute error,
   MAPE, SMAPE, MSLE, MASE, max error, R^2 for regression).
4. `04_cluster_bootstrap.py` -- source-level (literature-DOI) cluster
   bootstrap vs. a naive row-level bootstrap, on the two tasks with real
   source provenance (solvent-removal, thermal decomposition).
5. `05_cross_condition_transfer.py` -- tests whether a MOF's measured
   stability under one condition predicts its stability under another, on
   the real structural overlap between datasets, both at the label level
   and via a model-based transfer score compared against a single cheap
   geometric-feature baseline.
6. `06_sensitivity_analysis.py` -- permutation-importance feature
   sensitivity across three model families, and a RandomForest
   hyperparameter sweep, per task.
7. `07_leave_one_metal_out.py` -- extrapolation test holding out one metal
   at a time, with metal identity derived exactly from the metal-center
   nuclear-charge descriptor (not approximated).
8. `08_generate_figures.py` -- produces the core benchmark, cluster-bootstrap,
   cross-condition-transfer, feature-importance/hyperparameter, and
   harmonization-summary figures from the processed result files above.
9. `09_additional_analyses.py` -- three further analyses built from the
   outputs of steps 1-7: a Gini-coefficient/Lorenz-curve quantification of
   training-set source concentration, a confusion matrix for the water-
   stability task, and a periodic-table-class (lanthanide vs. transition
   metal) comparison of leave-one-metal-out performance with a Mann-Whitney
   test.
10. `10_additional_figures.py` -- produces the Lorenz-curve, effect-size,
    metal-group-comparison, confusion-matrix, and training-cost-vs-
    performance figures from step 9's output.
11. `11_full_analysis_suite.py` -- on the two source-DOI-bearing tasks
    (solvent-removal, thermal decomposition): a local-perturbation and
    Saltelli-sampled Sobol sensitivity analysis, a chemistry-vs-geometry
    feature-group ablation, partial-dependence curves, an epistemic-
    uncertainty calibration, a PCA/t-SNE representation analysis, a
    learning curve and computational-scaling check, a noise-robustness
    check, a worst-case failure-mode inspection, and a bootstrap
    bias-variance decomposition.
12. `12_full_analysis_figures.py` -- produces the Sobol-sensitivity,
    ablation, uncertainty-calibration, partial-dependence, representation,
    and learning-curve/scaling and noise-robustness figures from step 11's
    output.
13. `13_multitask_and_influence.py` -- on the solvent-removal/thermal-
    decomposition overlap: trains a joint multi-output model against the
    two single-task baselines from step 3, and runs a Cook's-distance
    influence-cleaning check on the thermal-decomposition task, refitting
    with the most influential training rows removed.
14. `14_schematic_figure.py` -- produces the study-design overview figure.

## Data

`data/processed/` contains this pipeline's own output (the harmonized
feature table, overlap tables, and every benchmark/bootstrap/transfer/
sensitivity/extrapolation result file), already included here so figures
can be regenerated without rerunning the full pipeline. `data/sources.md`
documents the raw third-party inputs needed to rerun steps 1-7 from
scratch. Rendered figure files are not distributed in this repository;
run the `*_figures.py` scripts to regenerate them locally.

## Requirements

Python 3.11; scikit-learn, xgboost, lightgbm, pandas, numpy, scipy,
matplotlib, SALib.
