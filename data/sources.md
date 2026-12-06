# Raw data sources

This repository does not redistribute the full raw datasets from their
original authors (large, and already public under their own licenses).
To reproduce the pipeline from scratch, download the following into
`data/raw/` with the exact layout below, then run the scripts in order.

## 1. Solvent-removal stability and thermal decomposition temperature

Source: Nandy, Terrones, Arunachalam, Duan, Kastner, Kulik, "MOFSimplify,
machine learning models with extracted stability data of three thousand
metal-organic frameworks," *Scientific Data* 2022, 9, 74.

Official data deposit: Zenodo record 5736562
(https://zenodo.org/records/5736562), file `SciData.zip`.

Unzip it so that the following paths exist:

```
data/raw/zenodo_scidata/extracted/SciData/json/solvent_removal/solvent_removal_stability.json
data/raw/zenodo_scidata/extracted/SciData/json/thermal/thermal_stability.json
data/raw/zenodo_scidata/extracted/SciData/models/thermal/train.csv
data/raw/zenodo_scidata/extracted/SciData/models/thermal/val.csv
data/raw/zenodo_scidata/extracted/SciData/models/thermal/test.csv
```

## 2. Water, acid, base, and boiling stability

Source: Terrones, Huang, Rivera, Yue, Hernandez, Kulik, "Metal-Organic
Framework Stability in Water and Harsh Environments from Data-Driven
Models Trained on the Diverse WS24 Data Set," *J. Am. Chem. Soc.* 2024,
146, 20333-20348.

Data file, released on the MOFSimplify GitHub repository
(https://github.com/hjkgrp/MOFSimplify):

```
data/raw/water_and_acid/features_and_labels.csv
data/raw/water_and_acid/split_water_label.csv
data/raw/water_and_acid/split_acid_label.csv
```

(from `model/water_and_acid/features_and_labels.csv` and
`model/water_and_acid/splits/{water_label,acid_label}.csv` in that
repository).

## 3. Underlying structural database

Both datasets above derive from: Chung, Haldoupis, Bucior, Haranczyk, Lee,
Vogiatzis, Ling, Milisavljevic, Zhang, Camp, Slater, Siepmann, Sholl, Snurr,
"Computation-Ready, Experimental Metal-Organic Framework (CoRE MOF) 2019
Dataset," Zenodo, 2019, DOI 10.5281/zenodo.3528250. Not needed directly to
run this pipeline, since structural descriptors are already embedded in
the two releases above, but is the ultimate source of every structure
identifier used throughout.
