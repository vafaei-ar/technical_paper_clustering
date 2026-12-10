#!/usr/bin/env python3
"""Verify aggregate sources and regenerate all five real-data Clustro figures.

No clustering refit. No patient-level export. Produces vector PDFs, 600-DPI PNGs,
and an aggregate-only SHA-256 manifest. Requires the existing local study outputs.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from regenerate_figures_4_5_checked import ROOT, check, required, sha256


FILES = ["fig1_workflow", "fig2_model_selection", "fig3_null_reference",
         "fig4_phenotypes", "fig5_robustness"]


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reporting-dir", default=str(ROOT / "results/methods_revision_reporting"))
    parser.add_argument("--outdir", default=str(ROOT / "results/final_paper_figures_v8610"))
    parser.add_argument("--anthony-dir", default=str(ROOT / "results/anthony_revision"))
    parser.add_argument("--only", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-frozen-hash-check", action="store_true",
                        help="Only for inspecting aggregate outputs, not for final figures")
    parser.add_argument("--dpi", type=int, default=600)
    args=parser.parse_args()
    if args.dpi < 500:
        parser.error("Publication PNGs must be generated at >=500 DPI")
    report_dir=Path(args.reporting_dir).resolve()
    outdir=Path(args.outdir).resolve()
    try:
        result=check(report_dir, not args.skip_frozen_hash_check)
        selected_files = [FILES[i - 1] for i in sorted(set(args.only))]
        prep_csv = Path(args.anthony_dir).resolve() / "preprocessing" / "preprocessing_sensitivity.csv"
        if 5 in args.only:
            prep_csv = required(prep_csv)
            manifest = required(prep_csv.with_name("manifest.json"))
            result["preprocessing_input_sha256"] = {p.name: sha256(p) for p in (prep_csv, manifest)}
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            for cohort, key in (("stroke", "data/stroke/stroke_cohort_imputed.parquet"),
                                ("sepsis", "data/sepsis/sepsis_cohort_imputed_safe.parquet")):
                recorded = metadata["cohorts"][cohort]
                if recorded["baseline_verified"] is not True:
                    raise ValueError(f"Unverified preprocessing baseline: {cohort}")
                if not args.skip_frozen_hash_check and recorded["input_sha256_expected"] != result["frozen_file_checks"][key]["sha256"]:
                    raise ValueError(f"Preprocessing input mismatch: {cohort}")
        if args.verify_only:
            print(json.dumps(result["cohorts"],indent=2))
            print("PRE-FLIGHT PASSED. No figures written.")
            return 0
        outdir.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ, CLUSTRO_REPORTING_DIR=str(report_dir), CLUSTRO_PREPROCESSING_CSV=str(prep_csv))
        subprocess.run([sys.executable,str(ROOT/"paper_figures/make_figures.py"),
                        "--outdir",str(outdir),"--pdf","--dpi",str(args.dpi),"--only",*map(str,args.only)],
                       cwd=ROOT,env=env,check=True)
        result["png_dpi_requested"]=args.dpi
        result["figure_sha256"]={}
        for stem in selected_files:
            for ext in ("png","pdf"):
                path=required(outdir/(stem+"."+ext))
                result["figure_sha256"][path.name]=sha256(path)
        # PNG dimension sanity check without changing any figure.
        from PIL import Image
        result["png_dimensions_px"]={}
        for stem in selected_files:
            with Image.open(outdir/(stem+".png")) as im:
                w,h=im.size
                if w < 4000:
                    raise RuntimeError(f"{stem} width {w}px is unexpectedly small")
                result["png_dimensions_px"][stem]=[w,h]
        (outdir/"figure_source_manifest.json").write_text(
            json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print("PASS: source checks, figure output dimensions and SHA-256 manifest")
        print(outdir)
        return 0
    except (FileNotFoundError,ValueError,KeyError,RuntimeError,subprocess.CalledProcessError) as exc:
        print("FAILED: "+str(exc),file=sys.stderr)
        return 2

if __name__=="__main__":
    raise SystemExit(main())
