# Coauthor follow-up: clustering robustness

This extension addresses Anthony's comments without replacing the published-analysis
baseline. It uses the original stroke (9,835 patients, 26 variables) and sepsis
(15,842 patients, 52 variables) inputs and selected three-cluster PCA k-means fits.
It does not introduce outcome prediction, MIMIC/eICU analyses, or new clinical
phenotype validity claims. Manuscript revision follows verification of the outputs.

## Run locally

Use the original analysis environment and the original local data and results.
From the repository root, with no conflicting tracked changes:

```bash
git fetch origin
git switch --track origin/chatgpt/anthony-robustness
python -m pytest -q tests/test_anthony_robustness.py

python scripts/anthony_robustness.py --stage ari \
  --output-dir results/anthony_revision/ari
python scripts/anthony_robustness.py --stage variability \
  --output-dir results/anthony_revision/variability
python scripts/anthony_robustness.py --stage preprocessing \
  --output-dir results/anthony_revision/preprocessing
python scripts/anthony_robustness.py --stage density \
  --output-dir results/anthony_revision/density
```

If the local branch already exists, use `git switch chatgpt/anthony-robustness`
instead. Use a new empty output directory on retries. Each command also accepts
`--cohort stroke` or `--cohort sepsis` (use distinct output directories).
Do not replace the original input files or archived analyses to make a check pass.
HDBSCAN is the implementation in scikit-learn >=1.3. Run the clinical analyses
only in the approved local environment.

## Analysis decisions

1. **Variability.** Read the archived detailed 50-subsample ARIs for all ten
   shortlisted candidates. Report median, quartiles, empirical 2.5th/97.5th
   percentiles, range, mean and SD. For each selected PCA k-means model, refit
   the same 50 original 80% subsamples and compute exact within-subsample
   silhouettes. Verify input fingerprints, cohort dimensions, baseline cluster
   sizes, PCA dimensions, full-cohort silhouette and each reproduced ARI.
   Overlapping subsamples describe variability, not a confidence interval for
   an independent population parameter.
2. **Preprocessing.** One operation at a time: remove clipping, use standard
   scaling, remove scaling, remove plausibility limits (sepsis), or remove
   log1p while retaining negative-value screening (sepsis). Keep the patient
   set, input features, original imputation, k=3, and seed 11 fixed. Refit
   PCA using the 90% variance rule. Report dimension, ARI, matched agreement,
   cluster sizes, silhouettes in alternative and primary geometry, and
   matched centroid-profile correlations in the original preprocessed feature
   space. These are specification stress tests, not recommendations to retain
   implausible values. PCA dimensionality can change as a consequence of
   preprocessing. Different geometries have non-equivalent silhouette scales;
   also report separation in the primary geometry for a common comparison.
3. **Density methods.** Use the same full-cohort PCA representation as primary
   k-means. Evaluate all 9 DBSCAN candidates (min_samples 10/30/60 crossed
   with the 50th/75th/90th percentile of the corresponding neighbor distance)
   and 4 HDBSCAN candidates (min_samples 10/30 crossed with 1%/2.5% of
   patients as minimum cluster size, at least 30). Retain all noise, collapsed,
   high-noise and invalid candidates in the output. Report non-noise silhouette
   with coverage, cluster sizes, and the primary silhouette on the identical
   assigned patient set. For each family, select the highest non-noise
   silhouette among candidates with at least 80% coverage, 2–10 clusters,
   and all clusters at least 30 patients and 1% of the cohort; break ties by
   coverage then candidate index. These are prespecified exploratory
   screening gates, not claims of optimality or superiority. If no candidate
   passes, report that result instead of relaxing gates. Refit each selected
   candidate in the same 50 original 80% samples, repeating preprocessing,
   PCA, neighbor-radius selection or fractional minimum cluster sizing.
   Report common-assigned ARI (only if each partition has >=2 clusters
   on the common assigned subset), common coverage, noise-status agreement
   and noise Jaccard, plus explicitly labeled ARI treating noise as one
   artificial label. Do not interpret all-noise agreement as stable clustering.
   Report empirical variability with the valid denominator and retain
   unsuccessful refits. This extension does not make reference-relative
   claims about density methods; a separate matched null experiment would
   be required for such claims.

## Return aggregate outputs

All new results are CSVs and a JSON manifest in each requested directory.
They contain no patient IDs, raw clinical feature values, or patient-level
labels. Inspect the files under institutional policy before sharing them.
For example, after all four stages complete, return only those directories:

```bash
cd results/anthony_revision
zip -r ../../anthony_aggregate_results.zip ari variability preprocessing density
```

Do not archive the whole repository, patient inputs, or original individual
cluster assignment files.

## Completion checklist

- [ ] Archive-only variability summary verified.
- [ ] Exact primary refits match archived ARIs.
- [ ] Preprocessing comparisons and baseline checks complete in both cohorts.
- [ ] Density grid and eligible-candidate stability complete in both cohorts.
- [ ] Review actual results for valid denominators, reproducibility and
  scientific interpretation. Do not select findings by favorable direction.
- [ ] Revise manuscript and supplement with the findings and limitations.
- [ ] Review coauthor feedback, ethics information and citation connections.

The code and tests do not establish clinical results until the above local
runs complete. No external validation or supervised prediction analysis
is required for the current scope.
