"""
Figure 5 -- Robustness differs across clustering specifications.

Panel A: silhouette and full-refit ARI across k.
Panel B: sensitivity to scaling.
Panel C: balanced-block weighting.
Panel D: WBC redundancy sensitivity in sepsis.
"""
from __future__ import annotations

import os
from pathlib import Path
import csv
import math
import json

import numpy as np

from clustro_style import *
import clustro_data as D

W, H = 15.0, 10.55
PW = W - 0.80
HALF = (PW - 0.36) / 2

# --------------------------------------------------------------------------- #
# USER-ADJUSTABLE DISPLAY SETTINGS
# Edit these dictionaries first when tuning Figure 5.
# --------------------------------------------------------------------------- #
TEXT_SIZE = {
    "figure_title": 18.0,
    "subhead": 10.6,
    "note_heading": 10.0,
    "note_body": 9.4,
    "bar_axis_label": 15.5,
    "bar_value": 16.0,
    "bar_label": 15.5,
    "k_axis_label": 15.0,
    "k_tick_label": 14.0,
    "k_value_label": 14.5,
    "cohort_legend": 10.4,
}

TEXT_POS = {
    "figure_title": (0.42, 0.48),
    "panel_a_origin": (0.40, 0.88),
    "panel_b_origin": (0.40 + HALF + 0.36, 0.88),
    "panel_c_origin": (0.40, 5.68),
    "panel_d_origin": (0.40 + HALF + 0.36, 5.68),
}

PANEL_SUB_SIZE = 10.4

STYLE = {
    "bar_height": 0.74,
}

BAR_H = STYLE["bar_height"]


def _subhead(ax, x, y, w, label, h=0.38):
    rbox(ax, x, y, w, h, fc="#E8F0F9", ec="none", r=0.07, z=2)
    txt(ax, x + w / 2, y + h / 2, label, size=TEXT_SIZE["subhead"], weight="bold", color=INK,
        ha="center", z=5)
    return y + h


def _note(ax, x, y, w, h, heading, body):
    """Side note, centred in its box and shrunk only if it would overflow."""
    rbox(ax, x, y, w, h, fc="#F2F7FC", ec="#D9E6F2", lw=0.9, r=0.10, z=2)
    hs, bs = TEXT_SIZE["note_heading"], TEXT_SIZE["note_body"]
    for _ in range(14):
        hh = text_height(heading, w - 0.32, hs)
        bh = text_height(body, w - 0.32, bs)
        if hh + 0.12 + bh <= h - 0.28:
            break
        hs *= 0.95
        bs *= 0.95
    yy = y + (h - (hh + 0.12 + bh)) / 2
    end = para(ax, x + 0.16, yy, heading, w - 0.32, size=hs, color=INK,
               weight="bold")
    para(ax, x + 0.16, end + 0.12, body, w - 0.32, size=bs, color=TEXT)


def _bar_panel(fig, ax, x0, y0, w, h, letter, title, subtitle, header,
               items, note=None, ylabel_w=1.30):
    panel(ax, x0, y0, w, h, letter=letter, title=title, subtitle=subtitle,
          sub_size=PANEL_SUB_SIZE)

    note_w = 2.30 if note else 0.0
    chart_x = x0 + 0.34
    chart_w = w - 0.68 - (note_w + 0.18 if note else 0.0)

    top = _subhead(ax, chart_x, y0 + 1.24, chart_w, header)

    bx, by = chart_x + ylabel_w, top + 0.30
    bw, bh = chart_w - ylabel_w - 0.60, h - (by - y0) - 0.82
    axb = axes_in(fig, bx, by, bw, bh)
    tidy_axes(axb, grid="x", spines=("bottom",))
    axb.set_xlim(0, 1.0)
    axb.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_ylim(len(items) - 0.5, -0.5)
    axb.set_yticks([])
    axb.set_xlabel("ARI (1 = identical)", fontsize=TEXT_SIZE["bar_axis_label"], color=TEXT, labelpad=5)

    for i, (label, value, color) in enumerate(items):
        axb.barh(i, value, height=BAR_H, color=color, zorder=4)
        axb.text(value + 0.022, i, f"{value:.3f}", va="center", ha="left",
                 fontsize=TEXT_SIZE["bar_value"], color=TEXT, zorder=5)
        axb.text(-0.028, i, label, va="center", ha="right", fontsize=TEXT_SIZE["bar_label"],
                 color=TEXT, transform=axb.get_yaxis_transform(), zorder=5)

    if note:
        nx = x0 + w - 0.34 - note_w
        _note(ax, nx, top + 0.18, note_w, h - (top - y0) - 0.52, *note)
    return axb


def panel_a(fig, ax):
    x0, y0 = TEXT_POS["panel_a_origin"]
    w, h = HALF, 4.60
    panel(ax, x0, y0, w, h, letter="A", title="$k$ sensitivity",
          subtitle="Cluster count changes the separation-stability\n"
                   "tradeoff differently in stroke and sepsis",
          sub_size=PANEL_SUB_SIZE)

    sw = (w - 0.64 - 0.22) / 2
    max_sil = max(max(D.SIL_BY_K["Stroke"]), max(D.SIL_BY_K["Sepsis"]))
    sil_top = max(0.20, np.ceil((max_sil + 0.01) * 20) / 20)
    specs = [
        (x0 + 0.32, "Silhouette score", D.SIL_BY_K, (0.0, sil_top),
         np.linspace(0, sil_top, 6), "Silhouette score", "%.3f"),
        (x0 + 0.32 + sw + 0.22, "Mean full-refit ARI", D.ARI_BY_K, (0.0, 1.05),
         [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "Mean full-refit ARI", "%.3f"),
    ]

    for sx, header, data, ylim, yticks, ylab, fmt in specs:
        top = _subhead(ax, sx, y0 + 1.34, sw, header)
        axl = axes_in(fig, sx + 0.66, top + 0.22, sw - 0.80,
                      h - (top - y0) - 1.06)
        tidy_axes(axl, grid="none", spines=("left", "bottom"))
        axl.set_xlim(1.62, 4.38)
        axl.set_ylim(*ylim)
        axl.set_xticks(D.K_GRID)
        axl.set_yticks(yticks)
        axl.set_xlabel("Number of clusters ($k$)", fontsize=TEXT_SIZE["k_axis_label"],
                       color=TEXT, labelpad=4)
        axl.set_ylabel(ylab, fontsize=TEXT_SIZE["k_axis_label"], color=TEXT, labelpad=4)
        axl.tick_params(labelsize=TEXT_SIZE["k_tick_label"])

        axl.axvspan(D.K_SELECTED - 0.28, D.K_SELECTED + 0.28,
                    color="#EAF2FA", zorder=1)
        axl.axvline(D.K_SELECTED, color="#9AA9B8", ls=(0, (4, 3)),
                    lw=1.0, zorder=2)

        for cohort, color in (("Stroke", BLUE), ("Sepsis", ORANGE)):
            ys = data[cohort]
            axl.plot(D.K_GRID, ys, "-o", color=color, lw=1.8, ms=7,
                     markeredgecolor="white", markeredgewidth=0.8, zorder=5)
            competing = data["Sepsis" if cohort == "Stroke" else "Stroke"]
            for index, (k, v) in enumerate(zip(D.K_GRID, ys)):
                # Label the higher series above and the lower series below.
                # Fixed cohort-specific offsets collide when their order swaps.
                above = v >= competing[index]
                off = (0.065 if above else -0.065) * (ylim[1] - ylim[0])
                axl.annotate(fmt % v, (k, v + off), ha="center",
                             va="bottom" if above else "top",
                             fontsize=TEXT_SIZE["k_value_label"], color=color,
                             weight="bold", zorder=6)

    ly = y0 + h - 0.16
    lx = x0 + (w - 4.90) / 2
    for cohort, color, n in (("Stroke", BLUE, D.N_STROKE),
                             ("Sepsis", ORANGE, D.N_SEPSIS)):
        ax.plot([lx, lx + 0.46], [ly, ly], color=color, lw=1.8, zorder=4)
        ax.plot([lx + 0.23], [ly], marker="o", ms=6.5, color=color,
                markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        txt(ax, lx + 0.60, ly, f"{cohort} ($n$ = {n:,})", size=TEXT_SIZE["cohort_legend"],
            color=TEXT, va="center")
        lx += 2.55



def scaling_items():
    """Read actual preprocessing sensitivity output; fail if absent or mismatched."""
    path = Path(os.environ.get(
        "CLUSTRO_PREPROCESSING_CSV",
        str(Path(__file__).resolve().parents[1] / "results/anthony_revision/preprocessing/preprocessing_sensitivity.csv"),
    ))
    manifest = json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    if manifest.get("stage") != "preprocessing" or manifest.get("reference_seed") != 11:
        raise ValueError("Unexpected preprocessing manifest")
    expected = {"stroke": (9835, 14, 0.158480), "sepsis": (15842, 25, 0.169597)}
    for cohort in expected:
        if manifest.get("cohorts", {}).get(cohort, {}).get("baseline_verified") is not True:
            raise ValueError(f"Unverified primary baseline: {cohort}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    values = {}
    for row in rows:
        key = (row["cohort"], row["variant"])
        if key in values:
            raise ValueError(f"Duplicate preprocessing result: {key}")
        value = float(row["ari_vs_primary"])
        if not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f"Invalid ARI: {key}")
        values[key] = value
        if key[1] == "baseline":
            n, pcs, sil = expected[key[0]]
            sizes = json.loads(row["cluster_sizes"])
            if sum(sizes) != n or int(row["pca_components"]) != pcs or not math.isclose(
                float(row["silhouette_own_geometry"]), sil, abs_tol=0.000005
            ):
                raise ValueError(f"Baseline does not match study: {key[0]}")
    for cohort in ("stroke", "sepsis"):
        if values.get((cohort, "baseline")) != 1.0:
            raise ValueError(f"Missing or invalid primary baseline for {cohort}")
    return [
        (label, values[(cohort, variant)], color)
        for variant, desc in (("standard_scaling", "Standard"), ("no_scaling", "None"))
        for cohort, color in (("stroke", BLUE), ("sepsis", ORANGE))
        for label in (f"{desc}: {cohort}",)
    ]


def build(outdir="."):
    use_style()
    fig, ax = canvas(W, H)
    fig._crop_top_inches = 0.48
    # The manuscript caption supplies the figure number and title.

    panel_a(fig, ax)

    panel_b_x, panel_b_y = TEXT_POS["panel_b_origin"]
    _bar_panel(
        fig, ax, panel_b_x, panel_b_y, HALF, 4.60,
        "B", "Scaling sensitivity",
        "Standard scaling or no scaling changes assignments",
        "ARI vs. primary robust-scaled solution",
        scaling_items(),
        ylabel_w=2.15,
    )

    panel_c_x, panel_c_y = TEXT_POS["panel_c_origin"]
    _bar_panel(
        fig, ax, panel_c_x, panel_c_y, HALF, 4.60,
        "C", "Balanced-block weighting",
        "Moderate effect in stroke, substantial in sepsis",
        "ARI vs. primary (unweighted) solution",
        [("Stroke", D.ARI_BALANCED_BLOCK["Stroke"], BLUE),
         ("Sepsis", D.ARI_BALANCED_BLOCK["Sepsis"], ORANGE)],
        note=("Much higher sensitivity in sepsis",
              "Weighting substantially changes sepsis assignments; stroke "
              "is less affected."),
    )

    panel_d_x, panel_d_y = TEXT_POS["panel_d_origin"]
    _bar_panel(
        fig, ax, panel_d_x, panel_d_y, HALF, 4.60,
        "D", "WBC redundancy sensitivity in sepsis",
        "Sepsis is sensitive to WBC feature coding",
        "ARI vs. primary sepsis solution ($k$ = 3)",
        [(k.replace("WBC ", ""), v, ORANGE) for k, v in D.ARI_WBC_REDUNDANCY.items()],
        note=("Sepsis depends on WBC specification",
              "Dropping WBC counts or percentages substantially changes the "
              "sepsis clusters."),
        ylabel_w=1.55,
    )

    return save(fig, os.path.join(outdir, "fig5_robustness.png"))


if __name__ == "__main__":
    print(build())