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
    name = name.strip()
    return SUFFIX_RE.sub("", name)


def load_solvent():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "solvent_removal" / "solvent_removal_stability.json") as f:
        entries = json.load(f)
    out = {}
    for e in entries:
        if not e.get("doi"):
            continue
        key = normalize(e["CoRE_name"])
        out[key] = {
            "solvent_label": e.get("assigned_solvent_removal_stability"),
            "solvent_doi": e.get("doi"),
            "solvent_partition": e.get("partition"),
            "solvent_ann_pred": e.get("ANN_predicted_solvent_removal_stability"),
            "solvent_ann_prob": e.get("ANN_prediction_probability"),
        }
    return out


def load_thermal():
    with open(RAW / "zenodo_scidata" / "extracted" / "SciData" / "json" / "thermal" / "thermal_stability.json") as f:
        entries = json.load(f)
    out = {}
    for e in entries:
        key = normalize(e["CoRE_name"])
        out[key] = {
            "thermal_Tdecomp": e.get("assigned_T_decomp"),
            "thermal_doi": e.get("doi"),
            "thermal_partition": e.get("partition"),
            "thermal_ann_pred": e.get("ANN_predicted_T_decomp"),
        }
    return out


def load_water_acid():
    path = RAW / "water_and_acid" / "features_and_labels.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        key = normalize(r["MOF_name"])
        out[key] = {
            "wa_data_set": r["data_set"],
            "water_label": r["water_label"],
            "acid_label": r["acid_label"],
            "base_label": r["base_label"],
            "boiling_label": r["boiling_label"],
        }
    return out


def main():
    solvent = load_solvent()
    thermal = load_thermal()
    water = load_water_acid()

    all_keys = set(solvent) | set(thermal) | set(water)

    fields = [
        "MOF_name",
        "has_solvent", "solvent_label", "solvent_doi", "solvent_partition",
        "has_thermal", "thermal_Tdecomp", "thermal_doi", "thermal_partition",
        "has_water_acid", "wa_data_set", "water_label", "acid_label", "base_label", "boiling_label",
    ]

    out_path = PROCESSED / "master_join_table.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key in sorted(all_keys):
            row = {"MOF_name": key}
            s = solvent.get(key)
            row["has_solvent"] = int(s is not None)
            if s:
                row.update({k: v for k, v in s.items() if k in fields})
            t = thermal.get(key)
            row["has_thermal"] = int(t is not None)
            if t:
                row.update({k: v for k, v in t.items() if k in fields})
            wa = water.get(key)
            row["has_water_acid"] = int(wa is not None)
            if wa:
                row.update({k: v for k, v in wa.items() if k in fields})
            w.writerow(row)

    n_solvent = sum(1 for k in all_keys if k in solvent)
    n_thermal = sum(1 for k in all_keys if k in thermal)
    n_water = sum(1 for k in all_keys if k in water)
    n_sol_therm = sum(1 for k in all_keys if k in solvent and k in thermal)
    n_sol_water = sum(1 for k in all_keys if k in solvent and k in water)
    n_therm_water = sum(1 for k in all_keys if k in thermal and k in water)
    n_all_three = sum(1 for k in all_keys if k in solvent and k in thermal and k in water)

    summary = {
        "total_unique_MOF_identifiers": len(all_keys),
        "n_solvent_labeled": n_solvent,
        "n_thermal_labeled": n_thermal,
        "n_water_acid_labeled": n_water,
        "overlap_solvent_AND_thermal": n_sol_therm,
        "overlap_solvent_AND_water_acid": n_sol_water,
        "overlap_thermal_AND_water_acid": n_therm_water,
        "overlap_all_three": n_all_three,
    }

    with open(PROCESSED / "overlap_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
