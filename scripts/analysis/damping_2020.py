#!/usr/bin/env python3
"""Measure spatial damping on the 141 common 2020 endpoints."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import importlib.util
import math
import os
import platform
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/seed_damping_mpl")

import matplotlib.pyplot as plt
import numpy as np

from seed.dryness import msdi as drought

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SEED_INPUT_ROOT", REPO / "data" / "raw"))
OUT = Path(os.environ.get("SEED_ANALYSIS_OUTPUT", REPO / "outputs" / "damping"))
ANALYSIS_DIR = ROOT / "independent_holdout_2020/metrics/analysis_arrays"
TRAINING = ROOT / "watershed_gnn/datasets/daily_aligned_watershed.npz"
FIG15_CACHE = REPO / "figures/data/usdm_2020.npz"

START = np.datetime64("2020-08-13", "D")
STOP = np.datetime64("2020-12-31", "D")
OCT13 = np.datetime64("2020-10-13", "D")
LEADS = (7, 30, 90)
PRIMARY_VARIABLES = ("ET", "SM", "joint_score")
ALL_VARIABLES = (
    "ET",
    "SM",
    "joint_score",
    "joint_score_SEED_ET_ELM_SM",
    "joint_score_ELM_ET_SEED_SM",
)
CATEGORY_THRESHOLDS = {"D2+": 0.90, "D3+": 0.95, "D4": 0.98}
R_EARTH_KM = 6371.0088

OUTPUT_FILES = (
    "damping_daily.csv",
    "damping_summary.csv",
    "october_13_2020.csv",
    "category_area_daily.csv",
    "damping_diagnostics.png",
    "interpretation.md",
    "methods.md",
)


def read_npz(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        missing = set(keys).difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        return {key: np.asarray(archive[key]).copy() for key in keys}


def mean_abs_gradient(
    field: np.ndarray, mask: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> tuple[float, int]:
    """Mean absolute first difference per km over valid cardinal-neighbor edges."""
    if field.shape != mask.shape or field.shape != lat.shape or field.shape != lon.shape:
        raise ValueError("Gradient inputs have different shapes")
    vertical = mask[1:, :] & mask[:-1, :]
    horizontal = mask[:, 1:] & mask[:, :-1]
    dlat = np.deg2rad(np.abs(lat[1:, :] - lat[:-1, :]))
    lat_mid = np.deg2rad((lat[:, 1:] + lat[:, :-1]) / 2.0)
    dlon = np.deg2rad(np.abs(lon[:, 1:] - lon[:, :-1]))
    dy = R_EARTH_KM * dlat
    dx = R_EARTH_KM * np.cos(lat_mid) * dlon
    if np.any(dy[vertical] <= 0) or np.any(dx[horizontal] <= 0):
        raise ValueError("Grid has nonpositive neighbor distances")
    gy = np.abs(field[1:, :] - field[:-1, :])[vertical] / dy[vertical]
    gx = np.abs(field[:, 1:] - field[:, :-1])[horizontal] / dx[horizontal]
    values = np.concatenate((gy.astype(np.float64), gx.astype(np.float64)))
    if not values.size or not np.isfinite(values).all():
        raise ValueError("No valid finite neighbor gradients")
    return float(values.mean()), int(values.size)


def spatial_metrics(
    elm: np.ndarray,
    seed: np.ndarray,
    mask: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> dict[str, float | int]:
    if not np.all(mask <= (np.isfinite(elm) & np.isfinite(seed))):
        raise ValueError("Metric mask includes a nonfinite ELM or SEED value")
    e = elm[mask].astype(np.float64)
    s = seed[mask].astype(np.float64)
    if e.size < 2:
        raise ValueError("Insufficient paired spatial support")
    elm_sd = float(np.std(e, ddof=0))
    seed_sd = float(np.std(s, ddof=0))
    elm_p5, elm_p95 = np.percentile(e, [5.0, 95.0])
    seed_p5, seed_p95 = np.percentile(s, [5.0, 95.0])
    elm_range = float(elm_p95 - elm_p5)
    seed_range = float(seed_p95 - seed_p5)
    elm_grad, elm_edges = mean_abs_gradient(elm, mask, lat, lon)
    seed_grad, seed_edges = mean_abs_gradient(seed, mask, lat, lon)
    denominators = (elm_sd, elm_range, elm_grad)
    if any(not math.isfinite(value) or value <= 0 for value in denominators):
        raise ValueError(f"Invalid ELM denominator(s): {denominators}")
    if elm_edges != seed_edges:
        raise ValueError("ELM and SEED gradient edge counts differ")
    return {
        "n_valid_cells": int(e.size),
        "n_valid_gradient_edges": elm_edges,
        "elm_spatial_sd": elm_sd,
        "seed_spatial_sd": seed_sd,
        "R_SD": seed_sd / elm_sd,
        "elm_p5": float(elm_p5),
        "elm_p95": float(elm_p95),
        "elm_robust_range": elm_range,
        "seed_p5": float(seed_p5),
        "seed_p95": float(seed_p95),
        "seed_robust_range": seed_range,
        "R_90": seed_range / elm_range,
        "elm_mean_abs_gradient_per_km": elm_grad,
        "seed_mean_abs_gradient_per_km": seed_grad,
        "R_grad": seed_grad / elm_grad,
    }


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    if not rows:
        raise ValueError(f"No rows for {path}")
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def summarize(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    q05, q25, q50, q75, q95 = np.percentile(values, [5, 25, 50, 75, 95])
    return {
        "n_dates": int(values.size),
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "IQR": float(q75 - q25),
        "mean": float(values.mean()),
        "p05": float(q05),
        "p95": float(q95),
    }


def software_versions() -> dict[str, str]:
    packages = ("numpy", "scipy", "matplotlib", "pandas", "Pillow", "cartopy")
    result = {"Python": platform.python_version()}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not installed"
    return result


def main() -> None:
    global ROOT, OUT, ANALYSIS_DIR, TRAINING
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    ROOT, OUT = args.input_root.resolve(), args.output.resolve()
    ANALYSIS_DIR = ROOT / "independent_holdout_2020/metrics/analysis_arrays"
    TRAINING = ROOT / "watershed_gnn/datasets/daily_aligned_watershed.npz"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:
        if (OUT / name).exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {OUT / name}")

    loaded: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    keys = ("dates", "lat", "lon", "observed", "predicted")
    for variable in ("ET", "SM"):
        for lead in LEADS:
            path = ANALYSIS_DIR / f"{variable.lower()}_{lead}d_analysis.npz"
            loaded[(variable, lead)] = read_npz(path, keys)

    reference = loaded[("ET", 7)]
    dates_all = reference["dates"].astype("datetime64[D]")
    lat = reference["lat"].astype(np.float64)
    lon = reference["lon"].astype(np.float64)
    if dates_all.shape != (365,) or str(dates_all[0]) != "2020-01-01" or str(dates_all[-1]) != "2020-12-31":
        raise ValueError("Analysis archives do not contain the canonical 365 no-leap 2020 dates")
    if lat.shape != (142, 95) or lon.shape != lat.shape:
        raise ValueError("Unexpected grid shape")
    if not np.allclose(lat, lat[:, :1]) or not np.allclose(lon, lon[:1, :]):
        raise ValueError("Gradient calculation requires a rectilinear grid")
    if not np.all(np.diff(lat[:, 0]) > 0) or not np.all(np.diff(lon[0, :]) > 0):
        raise ValueError("Gradient calculation requires increasing coordinates")

    for variable in ("ET", "SM"):
        base = loaded[(variable, 7)]
        for lead in LEADS:
            values = loaded[(variable, lead)]
            for key in ("dates", "lat", "lon"):
                if not np.array_equal(base[key], values[key]):
                    raise ValueError(f"{variable} {key} differs at {lead}-day lead")
            if not np.array_equal(base["observed"], values["observed"], equal_nan=True):
                raise ValueError(f"ELM {variable} differs at {lead}-day lead")

    selected = (dates_all >= START) & (dates_all <= STOP)
    indices = np.flatnonzero(selected)
    dates = dates_all[selected]
    if dates.size != 141 or str(dates[0]) != str(START) or str(dates[-1]) != str(STOP):
        raise ValueError("The common endpoint interval is not exactly 141 dates")
    if not np.array_equal(np.diff(dates).astype(int), np.ones(140, dtype=int)):
        raise ValueError("The requested endpoint dates are not consecutive")

    fig15 = read_npz(FIG15_CACHE, ("lat", "lon", "land_mask"))
    normalized_lon = ((lon + 180.0) % 360.0) - 180.0
    if not np.array_equal(fig15["lat"], lat) or not np.array_equal(fig15["lon"], normalized_lon):
        raise ValueError("Figure 15 land mask does not align exactly with the analysis grid")
    land = fig15["land_mask"].astype(bool)
    if int(land.sum()) != 11276:
        raise ValueError("Figure 15 land-mask count changed unexpectedly")

    elm_et = loaded[("ET", 7)]["observed"][selected].astype(np.float32)
    elm_sm = loaded[("SM", 7)]["observed"][selected].astype(np.float32)
    seed_et = {lead: loaded[("ET", lead)]["predicted"][selected].astype(np.float32) for lead in LEADS}
    seed_sm = {lead: loaded[("SM", lead)]["predicted"][selected].astype(np.float32) for lead in LEADS}

    # Use the established 2015-2018 circular 31-day climatology without inference.
    with np.load(TRAINING, allow_pickle=False) as training:
        split_idx = int(np.asarray(training["split_idx"]).reshape(-1)[0])
        training_targets = np.asarray(training["grid_targets"][:split_idx], dtype=np.float32)
    if split_idx != 1460 or training_targets.shape != (1460, 142, 95, 2):
        raise ValueError("Unexpected 2015-2018 climatology source")
    clim_mean, clim_sd, clim_count = drought.circular_climatology(training_targets)
    noleap_doy = (indices + 1).astype(np.int16)
    elm_score = drought.score_fields(
        elm_et, elm_sm, noleap_doy, clim_mean, clim_sd, clim_count
    )
    score_cases: dict[int, dict[str, np.ndarray]] = {}
    for lead in LEADS:
        score_cases[lead] = {
            "joint_score": drought.score_fields(
                seed_et[lead], seed_sm[lead], noleap_doy, clim_mean, clim_sd, clim_count
            ),
            "joint_score_SEED_ET_ELM_SM": drought.score_fields(
                seed_et[lead], elm_sm, noleap_doy, clim_mean, clim_sd, clim_count
            ),
            "joint_score_ELM_ET_SEED_SM": drought.score_fields(
                elm_et, seed_sm[lead], noleap_doy, clim_mean, clim_sd, clim_count
            ),
        }

    # One date-specific mask per variable, held identical across all leads.
    et_mask = land[None, ...] & np.isfinite(elm_et)
    sm_mask = land[None, ...] & np.isfinite(elm_sm)
    for lead in LEADS:
        et_mask &= np.isfinite(seed_et[lead])
        sm_mask &= np.isfinite(seed_sm[lead])
    joint_mask = land[None, ...] & np.isfinite(elm_score)
    for lead in LEADS:
        for field in score_cases[lead].values():
            joint_mask &= np.isfinite(field)

    daily: list[dict[str, object]] = []
    by_identity: dict[tuple[str, int, str], dict[str, object]] = {}
    for date_pos, date in enumerate(dates):
        for lead in LEADS:
            field_pairs = {
                "ET": (elm_et[date_pos], seed_et[lead][date_pos], et_mask[date_pos]),
                "SM": (elm_sm[date_pos], seed_sm[lead][date_pos], sm_mask[date_pos]),
                **{
                    name: (elm_score[date_pos], field[date_pos], joint_mask[date_pos])
                    for name, field in score_cases[lead].items()
                },
            }
            for variable in ALL_VARIABLES:
                elm_field, seed_field, mask = field_pairs[variable]
                row: dict[str, object] = {
                    "date": str(date),
                    "lead_days": lead,
                    "variable": variable,
                    "mask_policy": "Figure15_US_land_and_common_finite_all_leads",
                }
                row.update(spatial_metrics(elm_field, seed_field, mask, lat, normalized_lon))
                daily.append(row)
                by_identity[(variable, lead, str(date))] = row

    # Add second-order joint effects on the ratio scale to the combined-score rows.
    for date in dates.astype(str):
        for lead in LEADS:
            combined = by_identity[("joint_score", lead, date)]
            et_only = by_identity[("joint_score_SEED_ET_ELM_SM", lead, date)]
            sm_only = by_identity[("joint_score_ELM_ET_SEED_SM", lead, date)]
            for metric in ("R_SD", "R_90", "R_grad"):
                combined[f"interaction_{metric}"] = (
                    float(combined[metric]) - float(et_only[metric]) - float(sm_only[metric]) + 1.0
                )

    # Quality check: shared masks make ELM components identical across lead comparisons.
    elm_fields = (
        "n_valid_cells",
        "n_valid_gradient_edges",
        "elm_spatial_sd",
        "elm_p5",
        "elm_p95",
        "elm_robust_range",
        "elm_mean_abs_gradient_per_km",
    )
    for variable in ALL_VARIABLES:
        for date in dates.astype(str):
            base = by_identity[(variable, 7, date)]
            for lead in (30, 90):
                other = by_identity[(variable, lead, date)]
                for field in elm_fields:
                    if not math.isclose(float(base[field]), float(other[field]), rel_tol=0.0, abs_tol=0.0):
                        raise ValueError(f"ELM {field} differs across leads for {variable} on {date}")
    if any(float(row[metric]) < 0 for row in daily for metric in ("R_SD", "R_90", "R_grad")):
        raise ValueError("A damping ratio is negative")

    summary_rows: list[dict[str, object]] = []
    for variable in ALL_VARIABLES:
        for lead in LEADS:
            subset = [row for row in daily if row["variable"] == variable and row["lead_days"] == lead]
            for metric in ("R_SD", "R_90", "R_grad"):
                row = {"variable": variable, "lead_days": lead, "metric": metric}
                row.update(summarize(np.array([float(item[metric]) for item in subset])))
                summary_rows.append(row)
            if variable == "joint_score":
                for metric in ("R_SD", "R_90", "R_grad"):
                    name = f"interaction_{metric}"
                    row = {"variable": "joint_score_interaction", "lead_days": lead, "metric": name}
                    row.update(summarize(np.array([float(item[name]) for item in subset])))
                    summary_rows.append(row)

    area_rows: list[dict[str, object]] = []
    latitude_weights = np.cos(np.deg2rad(lat))
    for date_pos, date in enumerate(dates):
        for lead in LEADS:
            mask = joint_mask[date_pos]
            weights = latitude_weights[mask]
            if not weights.size or float(weights.sum()) <= 0:
                raise ValueError("No positive category-area weight")
            target = elm_score[date_pos][mask]
            prediction = score_cases[lead]["joint_score"][date_pos][mask]
            for category, threshold in CATEGORY_THRESHOLDS.items():
                elm_event = target >= threshold
                seed_event = prediction >= threshold
                elm_cell = float(elm_event.mean())
                seed_cell = float(seed_event.mean())
                elm_area = float(np.sum(weights * elm_event) / np.sum(weights))
                seed_area = float(np.sum(weights * seed_event) / np.sum(weights))
                area_rows.append(
                    {
                        "date": str(date),
                        "lead_days": lead,
                        "category": category,
                        "score_threshold": threshold,
                        "n_valid_land_cells": int(mask.sum()),
                        "weighting_primary": "cos(latitude)",
                        "elm_area_fraction": elm_area,
                        "seed_area_fraction": seed_area,
                        "seed_minus_elm_area_fraction": seed_area - elm_area,
                        "elm_cell_count_fraction": elm_cell,
                        "seed_cell_count_fraction": seed_cell,
                        "seed_minus_elm_cell_count_fraction": seed_cell - elm_cell,
                    }
                )
    # The ELM categorical fractions must be lead-invariant for every date/category.
    for date in dates.astype(str):
        for category in CATEGORY_THRESHOLDS:
            rows = [r for r in area_rows if r["date"] == date and r["category"] == category]
            if len(rows) != 3 or len({float(r["elm_area_fraction"]) for r in rows}) != 1:
                raise ValueError(f"ELM category area differs across leads on {date}: {category}")

    write_csv(OUT / "damping_daily.csv", daily)
    write_csv(OUT / "damping_summary.csv", summary_rows)
    write_csv(OUT / "category_area_daily.csv", area_rows)

    october_rows: list[dict[str, object]] = []
    for row in daily:
        if row["date"] == str(OCT13):
            october_rows.append({"record_type": "spatial_damping", **row})
    for row in area_rows:
        if row["date"] == str(OCT13):
            october_rows.append({"record_type": "category_area", **row})
    write_csv(OUT / "october_13_2020.csv", october_rows)

    make_figure(daily, area_rows)


def summary_value(rows: list[dict[str, object]], variable: str, lead: int, metric: str, stat: str = "median") -> float:
    matches = [r for r in rows if r["variable"] == variable and r["lead_days"] == lead and r["metric"] == metric]
    if len(matches) != 1:
        raise ValueError((variable, lead, metric))
    return float(matches[0][stat])


def make_figure(daily: list[dict[str, object]], area_rows: list[dict[str, object]]) -> None:
    path = OUT / "damping_diagnostics.png"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    colors = {7: "#2A6FBB", 30: "#D17A22", 90: "#3C8D5A"}
    variable_labels = {"ET": "ET", "SM": "SM", "joint_score": "Joint score"}
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.8), constrained_layout=True)
    for ax, metric, ylabel, letter in (
        (axes[0, 0], "R_SD", "Spatial SD ratio (SEED / ELM)", "a"),
        (axes[0, 1], "R_90", "P95-P5 ratio (SEED / ELM)", "b"),
    ):
        positions, data, box_colors = [], [], []
        for var_pos, variable in enumerate(PRIMARY_VARIABLES, start=1):
            for offset, lead in zip((-0.24, 0.0, 0.24), LEADS, strict=False):
                positions.append(var_pos + offset)
                data.append([
                    float(r[metric]) for r in daily
                    if r["variable"] == variable and r["lead_days"] == lead
                ])
                box_colors.append(colors[lead])
        boxes = ax.boxplot(
            data,
            positions=positions,
            widths=0.19,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "white", "linewidth": 1.2},
            whiskerprops={"linewidth": 0.8},
            capprops={"linewidth": 0.8},
        )
        for patch, color in zip(boxes["boxes"], box_colors, strict=False):
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(0.88)
        ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(1, 4), [variable_labels[v] for v in PRIMARY_VARIABLES])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.5)
        ax.text(0.01, 0.98, letter, transform=ax.transAxes, va="top", fontweight="bold")
    handles = [plt.Line2D([0], [0], color=colors[lead], lw=6, label=f"{lead}-day") for lead in LEADS]
    axes[0, 1].legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="upper right")

    ax = axes[1, 0]
    oct_rows = [r for r in area_rows if r["date"] == str(OCT13)]
    x = np.arange(3, dtype=float)
    for lead in LEADS:
        values = [
            float(next(r for r in oct_rows if r["lead_days"] == lead and r["category"] == category)["seed_area_fraction"])
            for category in CATEGORY_THRESHOLDS
        ]
        ax.plot(x, np.array(values) * 100.0, marker="o", linewidth=1.6, color=colors[lead], label=f"SEED {lead}-day")
    elm_values = [
        float(next(r for r in oct_rows if r["category"] == category)["elm_area_fraction"])
        for category in CATEGORY_THRESHOLDS
    ]
    ax.plot(x, np.array(elm_values) * 100.0, marker="s", linewidth=1.8, color="#202020", label="ELM")
    ax.set_xticks(x, list(CATEGORY_THRESHOLDS))
    ax.set_ylabel("Area fraction on 13 Oct 2020 (%)")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5)
    ax.legend(frameon=False, fontsize=7.4, ncol=2)
    ax.text(0.01, 0.98, "c", transform=ax.transAxes, va="top", fontweight="bold")

    ax = axes[1, 1]
    for lead in LEADS:
        rows = [
            r for r in daily
            if r["variable"] == "joint_score"
            and r["lead_days"] == lead
            and "2020-09-01" <= str(r["date"]) <= "2020-10-31"
        ]
        xdates = [np.datetime64(str(r["date"]), "D") for r in rows]
        ax.plot(xdates, [float(r["R_SD"]) for r in rows], color=colors[lead], linewidth=1.35, label=f"{lead}-day")
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Joint-score R_SD")
    ax.set_xlabel("2020 endpoint date")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.5)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.text(0.01, 0.98, "d", transform=ax.transAxes, va="top", fontweight="bold")

    fig.suptitle("Spatial damping of SEED endpoint fields relative to ELM", fontsize=11, fontweight="semibold")
    fig.savefig(path, dpi=450, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)




if __name__ == "__main__":
    main()
