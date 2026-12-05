"""Re-score the archived matched writing-view by alignment-map comparison."""
import gzip
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "results/trained_views"
    names = ("mpnet", "natural-0", "positions-0", "natural-300", "positions-300")
    tables = {}
    for arm in names:
        with gzip.open(source / f"{arm}.jsonl.gz", "rt", encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        tables[arm] = {(r["world"], r["field"], r["subject"], r["version"]):
                       r["direct"]["completion"].strip() == r["answer"] for r in rows}
    keys = sorted(tables["mpnet"])
    assert all(set(table) == set(keys) for table in tables.values())
    report = {}
    rng = np.random.default_rng(411)
    world_draw = rng.integers(5, size=(10000, 5, 1))
    subject_draw = rng.integers(24, size=(10000, 5, 24))
    for field in ("color", "access code"):
        subset = [k for k in keys if k[1] == field]
        report[field] = {}
        for endpoint in ("per_query", "both_versions"):
            cells = {}
            for name in names:
                v = np.array([tables[name][k] for k in subset]).reshape(5, 24, 2)
                cells[name] = v.mean(2) if endpoint == "per_query" else v.all(2).astype(float)
            map_natural = cells["natural-300"] - cells["natural-0"]
            map_selected = cells["positions-300"] - cells["positions-0"]
            contrasts = {"map_natural": map_natural, "map_selected": map_selected,
                         "selected_minus_natural_at_300": cells["positions-300"] - cells["natural-300"],
                         "interaction": map_selected - map_natural}
            report[field][endpoint] = {
                "rates": {k:float(v.mean()) for k,v in cells.items()},
                "paired": {k:{"difference":float(v.mean()), "ci95":np.quantile(
                    v[world_draw,subject_draw].mean((1,2)), [.025,.975]).tolist()} for k,v in contrasts.items()},
            }
    out = root / "results/native_gate"
    out.mkdir(exist_ok=True)
    (out / "archived-view-factorial.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report["color"]["both_versions"]["paired"])


if __name__ == "__main__":
    main()
