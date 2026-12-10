"""Test scaling-panel source validation without private cohort data."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


def test_scaling_items_reads_aggregate_csv(tmp_path, monkeypatch):
    style = types.ModuleType("clustro_style")
    style.BLUE, style.ORANGE = "blue", "orange"
    monkeypatch.setitem(sys.modules, "clustro_style", style)
    monkeypatch.setitem(sys.modules, "clustro_data", types.ModuleType("clustro_data"))
    path = Path(__file__).resolve().parents[1] / "paper_figures" / "fig5_robustness.py"
    spec = importlib.util.spec_from_file_location("test_figure5_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = tmp_path / "preprocessing_sensitivity.csv"
    with data.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cohort", "variant", "ari_vs_primary", "pca_components",
                         "cluster_sizes", "silhouette_own_geometry"])
        for cohort, n, pcs, sil in (("stroke", 9835, 14, 0.158480),
                                    ("sepsis", 15842, 25, 0.169597)):
            writer.writerow([cohort, "baseline", 1, pcs, json.dumps([n]), sil])
            writer.writerow([cohort, "standard_scaling", .4, pcs, "[]", 0])
            writer.writerow([cohort, "no_scaling", .2, pcs, "[]", 0])
    manifest = tmp_path / "manifest.json"
    meta = {"stage": "preprocessing", "reference_seed": 11,
            "cohorts": {k: {"baseline_verified": True} for k in ("stroke", "sepsis")}}
    manifest.write_text(json.dumps(meta))
    monkeypatch.setenv("CLUSTRO_PREPROCESSING_CSV", str(data))
    assert [item[1] for item in mod.scaling_items()] == [.4, .4, .2, .2]
    meta["cohorts"]["stroke"]["baseline_verified"] = False
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Unverified primary baseline"):
        mod.scaling_items()
