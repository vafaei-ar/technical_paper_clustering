"""Tests of the coauthor follow-up using small, synthetic fixtures only."""
import copy

import numpy as np
import pandas as pd
import pytest

from scripts.anthony_robustness import (
    compare_noise, density_fit, density_grid, density_metrics, describe,
    preprocessing_variants, sample_indices,
)


def test_describe_quantiles_and_missing():
    d = describe([0., 1., 2., 3., np.nan])
    assert d["n_valid"] == 4
    assert d["median"] == 1.5
    assert d["p025"] == pytest.approx(.075)
    assert d["p975"] == pytest.approx(2.925)
    assert d["iqr"] == 1.5
    assert describe([None, np.nan]) == {"n_valid": 0}


def test_original_subsample_protocol():
    actual = sample_indices(100, 1001)
    expected = np.sort(np.random.default_rng(1001).choice(100, 80, replace=False))
    assert np.array_equal(actual, expected)


def test_preprocessing_isolates_operations():
    f = pd.DataFrame({"a": [-1., 2., 3.], "b": [0., 4., 7.]})
    cfg = {"preprocessing": {"scaler": "robust", "clip_quantiles": [.005, .995],
                              "log1p_features": ["a"], "plausibility_limits_path": "dummy.yaml"}}
    original = copy.deepcopy(cfg)
    variants = {name: (frame, config) for name, frame, config in preprocessing_variants(f, cfg)}
    assert len(variants) == 6
    for name, key, expected in [
        ("no_clipping", "clip_quantiles", None), ("standard_scaling", "scaler", "standard"),
        ("no_scaling", "scaler", "none"), ("no_plausibility_limits", "plausibility_limits_path", None),
        ("no_log1p_keep_negative_screen", "log1p_features", [])]:
        modified = copy.deepcopy(cfg["preprocessing"])
        modified[key] = expected
        assert variants[name][1]["preprocessing"] == modified
    assert np.isnan(variants["no_log1p_keep_negative_screen"][0].loc[0, "a"])
    assert f.loc[0, "a"] == -1
    assert cfg == original


def test_preprocessing_skips_inapplicable_operations():
    f = pd.DataFrame({"a": [1., 2., 3.]})
    cfg = {"preprocessing": {"scaler": "robust", "clip_quantiles": [.005, .995]}}
    assert [name for name, _, _ in preprocessing_variants(f, cfg)] == [
        "baseline", "no_clipping", "standard_scaling", "no_scaling"]


def test_noise_metrics_do_not_call_noise_a_cluster():
    z = np.arange(12).reshape(6, 2)
    d = density_metrics(z, np.full(6, -1))
    assert d["n_clusters"] == 0
    assert d["coverage"] == 0
    assert d["nonnoise_silhouette"] is None
    assert not d["eligible"]
    d = density_metrics(z, np.array([0, 0, 0, -1, -1, -1]))
    assert d["n_clusters"] == 1
    assert d["nonnoise_silhouette"] is None
    assert not d["eligible"]


def test_noise_metrics_report_coverage_and_gate():
    rng = np.random.default_rng(2)
    z = np.concatenate([rng.normal(-3, .1, (40, 2)), rng.normal(3, .1, (40, 2)),
                        rng.normal(0, 1, (20, 2))])
    labels = np.array([0]*40 + [1]*40 + [-1]*20)
    d = density_metrics(z, labels)
    assert d["coverage"] == pytest.approx(.8)
    assert d["noise_fraction"] == pytest.approx(.2)
    assert d["n_clusters"] == 2
    assert d["nonnoise_silhouette"] > .9
    assert d["eligible"]
    labels[0] = -1
    assert not density_metrics(z, labels)["eligible"]


def test_common_assigned_agreement_and_noise():
    a = np.array([0, 0, 1, 1, -1, -1])
    b = np.array([9, 9, 8, 8, 8, -1])
    d = compare_noise(a, b)
    assert d["ari_common_assigned"] == pytest.approx(1)
    assert d["common_assigned_fraction"] == pytest.approx(4/6)
    assert d["noise_jaccard"] == .5
    assert d["noise_status_agreement"] == pytest.approx(5/6)
    assert compare_noise(a, np.full(6, -1))["ari_common_assigned"] is None


def test_density_grid_is_bounded():
    grid = list(density_grid())
    assert len(grid) == 13
    assert sum(g["method"] == "dbscan" for g in grid) == 9
    assert sum(g["method"] == "hdbscan" for g in grid) == 4


@pytest.mark.parametrize("spec", [
    dict(method="dbscan", min_samples=10, distance_quantile=.9),
    dict(method="hdbscan", min_samples=10, min_cluster_fraction=.025)])
def test_density_methods_execute(spec):
    rng = np.random.default_rng(8)
    z = np.concatenate([rng.normal(-4, .15, (150, 3)), rng.normal(4, .15, (150, 3))])
    labels, params = density_fit(z, spec)
    assert len(labels) == len(z)
    assert density_metrics(z, labels)["n_clusters"] >= 2
    assert params
