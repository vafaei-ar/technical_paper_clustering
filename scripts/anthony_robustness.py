"""Coauthor robustness follow-up. Run from repo root on approved local data.

Writes aggregate metrics only. Does not replace the original results.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from tpcluster.core import prepare_matrix, reduce_matrix, fit_clusterer
from methods_revision_analyses import matched_agreement, centroid_profile_correlations

EXPECTED = {
    "stroke": dict(config="configs/stroke_methods_revision.yaml",
                   run="results/stroke_methods_revision/20260918_100745",
                   n=9835, p=26, sizes=[1478, 2660, 5697], components=14,
                   silhouette=0.1584804331538976, ari_mean=.957, ari_min=.900,
                   sha256="ce56d3cd81c578796592f21a707d1cd97fdf68068a393606aee286b1d54844ca"),
    "sepsis": dict(config="configs/sepsis.yaml",
                   run="results/sepsis/20260918_114409",
                   n=15842, p=52, sizes=[1362, 3026, 11454], components=25,
                   silhouette=0.1695973543712471, ari_mean=.975, ari_min=.914,
                   sha256="ed4fed84e5c3d533b2fc84177d471fc881e3b5a7e24c404faf10f75556963763"),
}
SEEDS = tuple(range(1001, 1051))
SEED = 11
FRACTION = .80


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def describe(values):
    """Empirical distribution, not a population confidence interval."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n_valid": 0}
    q = np.quantile(a, [.025, .25, .5, .75, .975])
    return dict(n_valid=len(a), mean=float(a.mean()),
                sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                p025=float(q[0]), q25=float(q[1]), median=float(q[2]),
                q75=float(q[3]), p975=float(q[4]), iqr=float(q[3]-q[1]),
                minimum=float(a.min()), maximum=float(a.max()))


def read_archive(cohort):
    e = EXPECTED[cohort]
    path = ROOT / e["run"] / "subsample_stability_full_refit_detailed.csv"
    d = pd.read_csv(path)
    candidates = yaml.safe_load((ROOT / "configs/methods_revision_candidates.yaml").read_text())[cohort]
    require(set(d.candidate) == {c["name"] for c in candidates}, "Unexpected archived candidates")
    require(set(d.dataset) == {cohort}, "Unexpected archived cohort")
    require(d.preprocessing_refit_within_subsample.astype(str).str.lower().eq("true").all(),
            "Archive must contain full-refit runs")
    require(np.allclose(d.sample_fraction, FRACTION, atol=1e-12, rtol=0), "Wrong sample fraction")
    require(d.sample_n.eq(int(np.floor(e["n"] * FRACTION))).all(), "Wrong sample size")
    require(d.reference_seed.eq(SEED).all(), "Wrong reference seed")
    for c in candidates:
        g = d[d.candidate == c["name"]]
        require(tuple(sorted(g.subsample_seed)) == SEEDS, "Missing or duplicate seeds")
        require(g.reduction.eq(c["reduction"]).all() and g.clusterer.eq(c["clusterer"]).all()
                and g.k.eq(c["k"]).all(), "Archive metadata mismatch")
        a = g.ari_vs_full.to_numpy(float)
        require(np.isfinite(a).all() and (np.abs(a) <= 1+1e-12).all(), "Invalid ARI")
    p = d[d.candidate == f"{cohort}_pca_kmeans_k3"].ari_vs_full
    require(abs(p.mean()-e["ari_mean"]) < .000501 and abs(p.min()-e["ari_min"]) < .000501,
            "Archived primary ARI differs from manuscript")
    return d, path


def sample_indices(n, seed):
    return np.sort(np.random.default_rng(seed).choice(n, int(np.floor(n*FRACTION)), replace=False))


def load_cohort(cohort):
    e = EXPECTED[cohort]
    cfg = yaml.safe_load((ROOT / e["config"]).read_text())
    path = ROOT / cfg["input_path"]
    require(cfg["dataset_name"] == cohort and sha256(path) == e["sha256"],
            "Cohort differs from manuscript; investigate instead of relaxing checks")
    frame = pd.read_parquet(path)
    require(len(frame) == e["n"] and len(cfg["features"]["primary"]) == e["p"],
            "Wrong cohort dimensions")
    require(frame[cfg["id_column"]].notna().all() and frame[cfg["id_column"]].is_unique,
            "Invalid patient identifiers")
    return frame, cfg


def fit_kmeans(frame, cfg, seed=SEED):
    _, _, x, *_ = prepare_matrix(frame, cfg["features"]["primary"], cfg["preprocessing"])
    z, meta = reduce_matrix(x, "pca", seed)
    labels = fit_clusterer(z, "kmeans", 3, seed)
    require(len(np.unique(labels)) == 3, "Degenerate k-means solution")
    return labels, z, x, meta


def baseline(frame, cfg, cohort):
    labels, z, x, meta = fit_kmeans(frame, cfg)
    e = EXPECTED[cohort]
    require(sorted(np.unique(labels, return_counts=True)[1]) == e["sizes"]
            and meta["n_components"] == e["components"], "Baseline size/PCA mismatch")
    require(np.isclose(silhouette_score(z, labels), e["silhouette"], atol=1e-6, rtol=0),
            "Baseline silhouette mismatch")
    return labels, z, x, meta


def variability(frame, cfg, cohort, d, base):
    primary = d[d.candidate == f"{cohort}_pca_kmeans_k3"].set_index("subsample_seed")
    rows = []
    for seed in SEEDS:
        ix = sample_indices(len(frame), seed)
        labels, z, _, meta = fit_kmeans(frame.iloc[ix].reset_index(drop=True), cfg, seed)
        ari = adjusted_rand_score(base[0][ix], labels)
        archived = primary.loc[seed, "ari_vs_full"]
        require(np.isclose(ari, archived, atol=1e-8, rtol=0),
                f"{cohort} seed {seed}: archived ARI mismatch")
        rows.append(dict(cohort=cohort, seed=seed, sample_n=len(ix), ari=float(ari),
                         archived_ari=float(archived), silhouette=float(silhouette_score(z, labels)),
                         pca_components=meta["n_components"]))
        print(f"{cohort} variability {seed-1000}/50", flush=True)
    return rows


def preprocessing_variants(frame, cfg):
    """Change one configured operation at a time; retain negative-value screening."""
    yield "baseline", frame, cfg
    for name, key, value in [("no_clipping", "clip_quantiles", None),
                             ("standard_scaling", "scaler", "standard"),
                             ("no_scaling", "scaler", "none"),
                             ("no_plausibility_limits", "plausibility_limits_path", None)]:
        if key == "plausibility_limits_path" and not cfg["preprocessing"].get(key):
            continue
        modified = copy.deepcopy(cfg)
        modified["preprocessing"][key] = value
        yield name, frame, modified
    log_features = cfg["preprocessing"].get("log1p_features", [])
    if log_features:
        modified = copy.deepcopy(cfg)
        modified["preprocessing"]["log1p_features"] = []
        f = frame.copy()
        for feature in log_features:
            v = pd.to_numeric(f[feature], errors="coerce")
            f[feature] = v.mask(v < 0)
        yield "no_log1p_keep_negative_screen", f, modified


def preprocessing(frame, cfg, cohort, base):
    ref, ref_z, ref_x, _ = base
    rows = []
    for name, f, modified in preprocessing_variants(frame, cfg):
        labels, z, _, meta = base if name == "baseline" else fit_kmeans(f, modified)
        agreement, mapping = matched_agreement(ref, labels)
        corr = centroid_profile_correlations(ref_x, ref, labels, mapping)
        sizes = np.unique(labels, return_counts=True)[1]
        rows.append(dict(cohort=cohort, variant=name, pca_components=meta["n_components"],
                         ari_vs_primary=float(adjusted_rand_score(ref, labels)),
                         matched_agreement=agreement,
                         silhouette_own_geometry=float(silhouette_score(z, labels)),
                         silhouette_primary_geometry=float(silhouette_score(ref_z, labels)),
                         smallest_cluster_n=int(sizes.min()),
                         smallest_cluster_fraction=float(sizes.min()/len(labels)),
                         cluster_sizes=json.dumps(sorted(sizes.tolist())),
                         mean_profile_correlation=float(corr.centroid_profile_correlation.mean()),
                         minimum_profile_correlation=float(corr.centroid_profile_correlation.min())))
        print(f"{cohort} preprocessing: {name}", flush=True)
    return rows


def density_grid():
    for m in (10, 30, 60):
        for q in (.50, .75, .90):
            yield dict(method="dbscan", min_samples=m, distance_quantile=q)
    for m in (10, 30):
        for f in (.01, .025):
            yield dict(method="hdbscan", min_samples=m, min_cluster_fraction=f)


def density_fit(z, spec):
    m = spec["min_samples"]
    if spec["method"] == "dbscan":
        # Explicit query includes the point itself, as does DBSCAN min_samples.
        d = NearestNeighbors(n_neighbors=m, n_jobs=1).fit(z).kneighbors(z)[0][:, -1]
        eps = float(np.quantile(d, spec["distance_quantile"]))
        # A zero radius is not a valid sklearn DBSCAN setting. Retain as failed.
        require(eps > 0, "Zero k-distance quantile")
        labels = DBSCAN(eps=eps, min_samples=m, n_jobs=1).fit_predict(z)
        return labels, dict(eps=eps)
    minimum = max(30, int(np.ceil(len(z)*spec["min_cluster_fraction"])))
    labels = HDBSCAN(min_cluster_size=minimum, min_samples=m, n_jobs=1).fit_predict(z)
    return labels, dict(min_cluster_size=minimum)


def density_metrics(z, labels):
    valid = labels >= 0
    sizes = np.unique(labels[valid], return_counts=True)[1]
    k = len(sizes)
    coverage = float(valid.mean())
    smallest = int(sizes.min()) if k else 0
    sil = float(silhouette_score(z[valid], labels[valid])) if 2 <= k < valid.sum() else None
    return dict(n_clusters=k, coverage=coverage, noise_fraction=1-coverage,
                smallest_cluster_n=smallest, smallest_cluster_fraction=smallest/len(labels),
                nonnoise_silhouette=sil, cluster_sizes=json.dumps(sorted(sizes.tolist())),
                eligible=bool(2 <= k <= 10 and coverage >= .8 and
                              smallest >= max(30, int(np.ceil(.01*len(labels)))) and sil is not None))


def compare_noise(ref, other):
    """Noise is not a cluster: report agreement with and without exclusion separately."""
    a, b = ref >= 0, other >= 0
    both = a & b
    noise_union = (~a | ~b).sum()
    both_clusters = len(np.unique(ref[both])) >= 2 and len(np.unique(other[both])) >= 2
    return dict(common_assigned_fraction=float(both.mean()),
                ari_common_assigned=float(adjusted_rand_score(ref[both], other[both]))
                if both_clusters else None,
                ari_noise_as_single_label=float(adjusted_rand_score(ref, other)),
                noise_status_agreement=float((a == b).mean()),
                noise_jaccard=float((~a & ~b).sum()/noise_union) if noise_union else None)


def density(frame, cfg, cohort, base):
    primary, z, _, _ = base
    grid_rows, refit_rows, selected_specs = [], [], []
    eligible = []
    for i, spec in enumerate(density_grid()):
        row = dict(cohort=cohort, candidate=i, **spec)
        try:
            lab, params = density_fit(z, spec)
        except ValueError as exc:
            grid_rows.append(dict(**row, status="invalid_parameter_or_degenerate",
                                  reason=str(exc), eligible=False))
            continue
        metrics = density_metrics(z, lab)
        assigned = lab >= 0
        k_primary_assigned = len(np.unique(primary[assigned]))
        primary_same_patients = (
            float(silhouette_score(z[assigned], primary[assigned]))
            if 2 <= k_primary_assigned < assigned.sum() else None
        )
        grid_rows.append(dict(**row, **params, **metrics, **compare_noise(primary, lab),
                              primary_silhouette_same_patients=primary_same_patients,
                              status="ok"))
        if metrics["eligible"]:
            eligible.append((i, spec, lab, metrics))
        print(f"{cohort} density grid {i+1}/13", flush=True)
    # Choose one eligible setting per family using conditional silhouette, after
    # coverage and size gates. Report every grid candidate, including failures.
    for method in ("dbscan", "hdbscan"):
        options = [t for t in eligible if t[1]["method"] == method]
        if not options:
            selected_specs.append(dict(cohort=cohort, method=method, selected=False,
                                       reason="No candidate met coverage, cluster count, and size gates"))
            continue
        i, spec, full, _ = max(options, key=lambda t: (t[3]["nonnoise_silhouette"], t[3]["coverage"], -t[0]))
        selected_specs.append(dict(cohort=cohort, candidate=i, selected=True, **spec))
        for seed in SEEDS:
            ix = sample_indices(len(frame), seed)
            _, _, scaled, *_ = prepare_matrix(frame.iloc[ix].reset_index(drop=True),
                                               cfg["features"]["primary"], cfg["preprocessing"])
            sub_z, meta = reduce_matrix(scaled, "pca", seed)
            row = dict(cohort=cohort, candidate=i, seed=seed, pca_components=meta["n_components"], **spec)
            try:
                lab, params = density_fit(sub_z, spec)
            except ValueError as exc:
                refit_rows.append(dict(**row, status="invalid_parameter_or_degenerate", reason=str(exc)))
                continue
            refit_rows.append(dict(**row, **params, **density_metrics(sub_z, lab),
                                   **compare_noise(full[ix], lab), status="ok"))
            print(f"{cohort} {method} refit {seed-1000}/50", flush=True)
    return grid_rows, selected_specs, refit_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["ari", "variability", "preprocessing", "density"], required=True)
    ap.add_argument("--cohort", choices=["stroke", "sepsis", "both"], default="both")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    require(Path.cwd().resolve() == ROOT, "Run from repository root")
    dest = args.output_dir
    require(not dest.exists() or (dest.is_dir() and not any(dest.iterdir())), "Use a new output directory")
    tables = {}
    manifest = dict(stage=args.stage, python=platform.python_version(), sklearn=sklearn.__version__,
                    numpy=np.__version__, pandas=pd.__version__, sample_fraction=FRACTION,
                    reference_seed=SEED, seeds=list(SEEDS), quantile_method="linear",
                    interpretation="Empirical resampling distributions, not population confidence intervals.",
                    cohorts={})
    def add(name, rows):
        tables.setdefault(name, []).extend(rows)
    for cohort in EXPECTED if args.cohort == "both" else [args.cohort]:
        e = EXPECTED[cohort]
        manifest["cohorts"][cohort] = {"input_sha256_expected": e["sha256"],
                                      "config_sha256": sha256(ROOT/e["config"])}
        if args.stage in ("ari", "variability"):
            d, path = read_archive(cohort)
            manifest["cohorts"][cohort]["archive_sha256"] = sha256(path)
            add("ari_variability", [dict(cohort=cohort, candidate=name, **describe(g.ari_vs_full))
                                     for name, g in d.groupby("candidate")])
        if args.stage == "ari":
            continue
        frame, cfg = load_cohort(cohort)
        base = baseline(frame, cfg, cohort)
        manifest["cohorts"][cohort]["baseline_verified"] = True
        if args.stage == "variability":
            detail = variability(frame, cfg, cohort, d, base)
            add("primary_refits", detail)
            add("silhouette_variability", [dict(cohort=cohort, **describe([r["silhouette"] for r in detail]))])
        elif args.stage == "preprocessing":
            add("preprocessing_sensitivity", preprocessing(frame, cfg, cohort, base))
        else:
            grid, chosen, refits = density(frame, cfg, cohort, base)
            add("density_grid", grid)
            add("density_selected", chosen)
            add("density_refits", refits)
            for spec in chosen:
                if not spec["selected"]:
                    continue
                rows = [r for r in refits if r["candidate"] == spec["candidate"] and r["status"] == "ok"]
                for metric in ("coverage", "n_clusters", "nonnoise_silhouette", "common_assigned_fraction",
                               "ari_common_assigned", "ari_noise_as_single_label", "noise_status_agreement", "noise_jaccard"):
                    add("density_variability", [dict(cohort=cohort, candidate=spec["candidate"],
                        metric=metric, n_attempted=len(SEEDS), **describe([r.get(metric, np.nan) for r in rows]))])
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if rows:
            pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(f"Aggregate results written to {dest}")


if __name__ == "__main__":
    main()
