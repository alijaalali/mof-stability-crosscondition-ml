import csv
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
PROCESSED = BASE / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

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


def load_water_acid():
    with open(RAW / "water_and_acid" / "features_and_labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return {normalize(r["MOF_name"]): r for r in rows}


def main():
    solvent = load_solvent()
    thermal = load_thermal()
    water = load_water_acid()

    solvent_feat = set(next(iter(solvent.values()))["features"].keys())
    thermal_feat = set(next(iter(thermal.values()))["features"].keys())
    water_feat_cols = [c for c in next(iter(water.values())).keys()
                        if c not in ("MOF_name", "data_set", "water_label", "acid_label", "base_label", "boiling_label")]
    water_feat = set(water_feat_cols)

    common_features = sorted(solvent_feat & thermal_feat & water_feat)

    all_keys = sorted(set(solvent) | set(thermal) | set(water))

    label_fields = [
        "has_solvent", "solvent_label", "solvent_doi", "solvent_partition",
        "has_thermal", "thermal_Tdecomp", "thermal_doi", "thermal_partition",
        "has_water_acid", "wa_data_set", "water_label", "acid_label", "base_label", "boiling_label",
        "n_sources_available",
    ]
    fieldnames = ["MOF_name"] + label_fields + common_features

    out_path = PROCESSED / "unified_feature_table.csv"
    n_rows_written = 0
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for key in all_keys:
            s = solvent.get(key)
            t = thermal.get(key)
            wa = water.get(key)
            n_sources = sum(x is not None for x in (s, t, wa))

            row = {"MOF_name": key, "n_sources_available": n_sources}
            row["has_solvent"] = int(s is not None)
            row["has_thermal"] = int(t is not None)
            row["has_water_acid"] = int(wa is not None)
            if s:
                row["solvent_label"] = s.get("assigned_solvent_removal_stability")
                row["solvent_doi"] = s.get("doi")
                row["solvent_partition"] = s.get("partition")
            if t:
                row["thermal_Tdecomp"] = t.get("assigned_T_decomp")
                row["thermal_doi"] = t.get("doi")
                row["thermal_partition"] = t.get("partition")
            if wa:
                row["wa_data_set"] = wa.get("data_set")
                row["water_label"] = wa.get("water_label")
                row["acid_label"] = wa.get("acid_label")
                row["base_label"] = wa.get("base_label")
                row["boiling_label"] = wa.get("boiling_label")

            # feature values: prefer solvent > thermal > water_acid when multiple sources agree
            # (checked for near-exact agreement in integrity check; pick first available, in that priority)
            feats = None
            if s:
                feats = s["features"]
            elif t:
                feats = t["features"]
            elif wa:
                feats = {c: wa.get(c) for c in water_feat_cols}

            if feats:
                for c in common_features:
                    row[c] = feats.get(c)

            w.writerow(row)
            n_rows_written += 1

    print(f"Wrote {out_path}: {n_rows_written} rows, {len(fieldnames)} columns ({len(common_features)} shared features)")

    # pairwise and triple overlap extraction tables, with DOI where available, for the cross-condition-transfer analysis
    def write_pair(name_a, dict_a, label_key_a, name_b, dict_b, label_key_b, doi_key_a=None, doi_key_b=None):
        common = sorted(set(dict_a) & set(dict_b))
        path = PROCESSED / f"overlap_{name_a}_x_{name_b}.csv"
        with open(path, "w", newline="") as f:
            fields = ["MOF_name", f"{name_a}_label", f"{name_b}_label"]
            if doi_key_a:
                fields.append(f"{name_a}_doi")
            if doi_key_b:
                fields.append(f"{name_b}_doi")
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for key in common:
                a = dict_a[key]
                b = dict_b[key]
                row = {
                    "MOF_name": key,
                    f"{name_a}_label": a[label_key_a] if isinstance(a, dict) and label_key_a in a else a.get(label_key_a),
                    f"{name_b}_label": b[label_key_b] if isinstance(b, dict) and label_key_b in b else b.get(label_key_b),
                }
                if doi_key_a:
                    row[f"{name_a}_doi"] = a.get(doi_key_a)
                if doi_key_b:
                    row[f"{name_b}_doi"] = b.get(doi_key_b)
                w.writerow(row)
        print(f"Wrote {path}: {len(common)} rows")

    write_pair("solvent", solvent, "assigned_solvent_removal_stability",
               "thermal", thermal, "assigned_T_decomp",
               doi_key_a="doi", doi_key_b="doi")
    write_pair("solvent", solvent, "assigned_solvent_removal_stability",
               "water", water, "water_label")
    write_pair("thermal", thermal, "assigned_T_decomp",
               "water", water, "water_label")

    # triple overlap
    common3 = sorted(set(solvent) & set(thermal) & set(water))
    path3 = PROCESSED / "overlap_all_three.csv"
    with open(path3, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "MOF_name", "solvent_label", "thermal_Tdecomp", "water_label",
            "acid_label", "base_label", "boiling_label", "solvent_doi", "thermal_doi",
        ])
        w.writeheader()
        for key in common3:
            w.writerow({
                "MOF_name": key,
                "solvent_label": solvent[key].get("assigned_solvent_removal_stability"),
                "thermal_Tdecomp": thermal[key].get("assigned_T_decomp"),
                "water_label": water[key].get("water_label"),
                "acid_label": water[key].get("acid_label"),
                "base_label": water[key].get("base_label"),
                "boiling_label": water[key].get("boiling_label"),
                "solvent_doi": solvent[key].get("doi"),
                "thermal_doi": thermal[key].get("doi"),
            })
    print(f"Wrote {path3}: {len(common3)} rows")


if __name__ == "__main__":
    main()
