#!/usr/bin/env python3
"""Compare 2019 SEED endpoints with satellite estimates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/seed_satellite_validation_mpl")

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from netCDF4 import Dataset
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SEED_INPUT_ROOT", REPO / "data" / "raw"))
OUT_ROOT = Path(os.environ.get("SEED_ANALYSIS_OUTPUT", REPO / "outputs" / "satellite_2019"))
FIGURE_DIR = OUT_ROOT / "figures"
DATA_DIR = OUT_ROOT / "data"
DIAGNOSTIC_DIR = OUT_ROOT / "diagnostics"
SMAP_DIR = ROOT / "satellite_validation" / "data" / "smap_2019"
MODIS_DIR = ROOT / "satellite_validation" / "data" / "modis_2019"

SMAP_ARCHIVE = ROOT / "SMAP_Archive.zip"
MODIS_ARCHIVE = ROOT / "Archive.zip"
SELECTION_MANIFEST = (
    REPO / "configs" / "evaluation" / "observations_2019.json"
)

YEAR = 2019
YEAR_START = np.datetime64("2019-01-01", "D")
YEAR_END = np.datetime64("2019-12-31", "D")
YEAR_DATES = np.arange(YEAR_START, YEAR_END + np.timedelta64(1, "D"), dtype="datetime64[D]")
HORIZONS = (7, 30, 90)
PANEL_LETTERS = "abc"
ARCHITECTURE_LABELS = {
    "autoregressive": "Autoregressive",
    "encdec": "Encoder-decoder",
    "seq2seq": "Sequence-to-map",
}
TARGET_INFO = {
    "ET": {
        "source": "MODIS MOD16A2GF",
        "unit_label": r"mm day$^{-1}$",
        "axis_limits": (0.0, 7.0),
        "bins": 180,
        "figure_name": "seed_vs_modis_et_density_2019",
        "support_label": "model-cell-composite",
    },
    "SM": {
        "source": "SMAP",
        "unit_label": r"m$^3$ m$^{-3}$",
        "axis_limits": (0.0, 0.50),
        "bins": 180,
        "figure_name": "seed_vs_smap_sm_density_2019",
        "support_label": "model-cell-day",
    },
}

MODIS_USER_GUIDE = "https://lpdaac.usgs.gov/documents/931/MOD16_User_Guide_V61.pdf"
MODIS_CONVERSION_REFERENCE = "https://forum.earthdata.nasa.gov/viewtopic.php?t=2806"
INK = "#17212B"
GRID = "#D8DEE3"


def configure_style() -> None:
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    mpl.use("Agg", force=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.titlesize": 8.4,
            "axes.labelsize": 8.2,
            "axes.linewidth": 0.7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "semibold",
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.55,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "savefig.dpi": 600,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def longitude_180(values: np.ndarray) -> np.ndarray:
    return ((np.asarray(values, dtype=float) + 180.0) % 360.0) - 180.0


def as_float(variable: Any) -> np.ndarray:
    values = variable[:]
    if np.ma.isMaskedArray(values):
        values = values.filled(np.nan)
    return np.asarray(values, dtype=float)


def load_selected_records() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with SELECTION_MANIFEST.open() as handle:
        manifest = json.load(handle)
    records = [record for record in manifest["records"] if record["target"] in TARGET_INFO]
    key_counts: dict[tuple[str, int], int] = defaultdict(int)
    for record in records:
        key_counts[(record["target"], int(record["horizon"]))] += 1
    expected = {(target, horizon) for target in TARGET_INFO for horizon in HORIZONS}
    if len(records) != 6 or set(key_counts) != expected or any(value != 1 for value in key_counts.values()):
        raise ValueError(f"Locked records do not contain one model per target/lead: {dict(key_counts)}")
    return manifest, records


def load_reference_grid(record: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = ROOT / record["corrected_2019_prediction"]["path"]
    with np.load(path, allow_pickle=False) as archive:
        lat = archive["lat"].astype(float)
        lon = archive["lon"].astype(float)
        dates = archive["dates"].astype("datetime64[D]")
        et_valid = np.isfinite(archive["observed_et"])
        sm_valid = np.isfinite(archive["observed_sm"])

    if lat.ndim != 2 or lon.shape != lat.shape:
        raise ValueError(f"Unexpected prediction grid shapes: lat={lat.shape}, lon={lon.shape}")
    if not np.array_equal(dates, YEAR_DATES):
        raise ValueError(f"Prediction dates are not the complete {YEAR} calendar year")
    if not np.array_equal(et_valid, sm_valid):
        raise ValueError("ET and SM valid-domain masks differ in the locked prediction archive")
    if not np.all(et_valid == et_valid[0]):
        raise ValueError("The SEED/ELM valid-domain mask changes with time")
    domain_mask = et_valid[0]

    lat_1d = lat[:, 0]
    lon_1d = lon[0, :]
    if not np.allclose(lat, lat_1d[:, None]) or not np.allclose(lon, lon_1d[None, :]):
        raise ValueError("SEED latitude/longitude grid is not rectilinear")
    if not np.allclose(np.diff(lat_1d), 0.125) or not np.allclose(np.diff(lon_1d), 0.125):
        raise ValueError("SEED grid is not regular at 0.125-degree spacing")
    return lat, lon, dates, domain_mask


def haversine_km(lat_a: np.ndarray, lon_a: np.ndarray, lat_b: np.ndarray, lon_b: np.ndarray) -> np.ndarray:
    lat_a_rad = np.deg2rad(lat_a)
    lat_b_rad = np.deg2rad(lat_b)
    delta_lat = lat_b_rad - lat_a_rad
    delta_lon = np.deg2rad(lon_b - lon_a)
    value = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat_a_rad) * np.cos(lat_b_rad) * np.sin(delta_lon / 2.0) ** 2
    )
    return 6371.0088 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(value)))


def load_smap_to_model_grid(
    model_lat: np.ndarray,
    model_lon: np.ndarray,
    domain_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    files = sorted(SMAP_DIR.glob("SMAP_AMPM_avg_2019_*.nc"))
    if len(files) != 12:
        raise FileNotFoundError(f"Expected 12 extracted 2019 SMAP files in {SMAP_DIR}; found {len(files)}")

    height, width = model_lat.shape
    grid_size = height * width
    total_size = len(YEAR_DATES) * grid_size
    sums = np.zeros(total_size, dtype=np.float64)
    counts = np.zeros(total_size, dtype=np.uint16)
    lat_1d = model_lat[:, 0]
    lon_1d = model_lon[0, :]
    lat_origin = float(lat_1d[0])
    lon_origin = float(lon_1d[0])
    spacing = 0.125

    input_records = 0
    physical_records = 0
    extent_records = 0
    domain_records = 0
    matched_dates: set[np.datetime64] = set()
    distance_sum = 0.0
    distance_max = 0.0
    source_titles: set[str] = set()
    source_units: set[str] = set()
    member_diagnostics = []

    for path in files:
        with Dataset(path) as dataset:
            required = {"soil_moisture", "time", "lat", "lon"}
            if not required.issubset(dataset.variables):
                raise ValueError(f"{path} lacks required variables {sorted(required)}")
            source_titles.add(str(getattr(dataset, "title", "")))
            source_units.add(str(getattr(dataset.variables["soil_moisture"], "units", "")))
            time_variable = dataset.variables["time"]
            if str(getattr(time_variable, "units", "")) != "days since 1970-01-01 00:00:00":
                raise ValueError(f"Unexpected SMAP time units in {path}: {getattr(time_variable, 'units', None)}")
            times = as_float(time_variable)
            lat = as_float(dataset.variables["lat"])
            lon = as_float(dataset.variables["lon"])
            observed = as_float(dataset.variables["soil_moisture"])

        if not (times.shape == lat.shape == lon.shape == observed.shape):
            raise ValueError(f"SMAP observation arrays differ in shape in {path}")
        rounded_times = np.rint(times)
        if not np.all(np.isfinite(times) & (np.abs(times - rounded_times) < 1e-8)):
            raise ValueError(f"SMAP time values are not exact whole days in {path}")
        dates = np.datetime64("1970-01-01", "D") + rounded_times.astype("timedelta64[D]")
        day_index = (dates - YEAR_START).astype(int)
        lon_360 = lon % 360.0

        input_records += int(observed.size)
        physical = (
            np.isfinite(observed)
            & np.isfinite(lat)
            & np.isfinite(lon_360)
            & (observed >= 0.0)
            & (observed <= 1.0)
            & (day_index >= 0)
            & (day_index < len(YEAR_DATES))
        )
        physical_records += int(physical.sum())
        row = np.floor((lat - lat_origin) / spacing + 0.5).astype(np.int64)
        col = np.floor((lon_360 - lon_origin) / spacing + 0.5).astype(np.int64)
        in_extent = physical & (row >= 0) & (row < height) & (col >= 0) & (col < width)
        extent_records += int(in_extent.sum())
        in_domain = in_extent.copy()
        extent_indices = np.flatnonzero(in_extent)
        in_domain[extent_indices] &= domain_mask[row[extent_indices], col[extent_indices]]
        domain_records += int(in_domain.sum())
        if not np.any(in_domain):
            raise ValueError(f"No SMAP observations collocate with the model domain in {path}")

        selected = np.flatnonzero(in_domain)
        selected_row = row[selected]
        selected_col = col[selected]
        center_lat = lat_1d[selected_row]
        center_lon = lon_1d[selected_col]
        lat_error = np.abs(lat[selected] - center_lat)
        lon_error = np.abs(lon_360[selected] - center_lon)
        if np.max(lat_error) > spacing / 2.0 + 1e-6 or np.max(lon_error) > spacing / 2.0 + 1e-6:
            raise ValueError("A SMAP point was assigned outside the half-cell SEED footprint")
        distances = haversine_km(lat[selected], lon_360[selected], center_lat, center_lon)
        distance_sum += float(np.sum(distances))
        distance_max = max(distance_max, float(np.max(distances)))

        keys = (
            day_index[selected].astype(np.int64) * grid_size
            + selected_row * width
            + selected_col
        )
        key_counts = np.bincount(keys, minlength=total_size)
        if int(np.max(key_counts)) > np.iinfo(np.uint16).max:
            raise OverflowError("SMAP per-cell/day count exceeds uint16 storage")
        sums += np.bincount(keys, weights=observed[selected], minlength=total_size)
        counts += key_counts.astype(np.uint16)
        matched_dates.update(np.unique(dates[selected]).tolist())
        member_diagnostics.append(
            {
                "path": str(path),
                "records": int(observed.size),
                "accepted_model_domain_records": int(len(selected)),
                "date_min": str(np.min(dates[selected])),
                "date_max": str(np.max(dates[selected])),
            }
        )

    observed_grid = np.full(total_size, np.nan, dtype=np.float32)
    has_observation = counts > 0
    observed_grid[has_observation] = (sums[has_observation] / counts[has_observation]).astype(np.float32)
    observed_grid = observed_grid.reshape(len(YEAR_DATES), height, width)
    count_grid = counts.reshape(len(YEAR_DATES), height, width)
    observed_grid[:, ~domain_mask] = np.nan
    count_grid[:, ~domain_mask] = 0

    daily_coverage = np.sum(np.isfinite(observed_grid), axis=(1, 2))
    positive_counts = count_grid[count_grid > 0]
    observed_day_mask = daily_coverage > 0
    if int(observed_day_mask.sum()) < 2:
        raise ValueError("SMAP provides fewer than two collocated observation days in 2019")
    missing_dates = [str(date) for date in YEAR_DATES[~observed_day_mask]]
    diagnostics = {
        "product": "SMAP 9-km daily soil moisture, AM-PM averaged",
        "source_titles": sorted(source_titles),
        "source_units": sorted(source_units),
        "files": member_diagnostics,
        "input_records": input_records,
        "physical_records_0_to_1": physical_records,
        "records_in_model_extent": extent_records,
        "records_in_valid_model_domain": domain_records,
        "matched_calendar_days": int(observed_day_mask.sum()),
        "missing_calendar_days": int((~observed_day_mask).sum()),
        "missing_dates_no_fill_or_substitution": missing_dates,
        "aligned_model_cell_days": int(np.isfinite(observed_grid).sum()),
        "covered_model_cells": int(np.any(np.isfinite(observed_grid), axis=0).sum()),
        "daily_covered_cells_min_median_max": [
            int(np.min(daily_coverage)),
            float(np.median(daily_coverage)),
            int(np.max(daily_coverage)),
        ],
        "source_observations_per_cell_day_min_median_max": [
            int(np.min(positive_counts)),
            float(np.median(positive_counts)),
            int(np.max(positive_counts)),
        ],
        "point_to_assigned_cell_center_distance_km_mean": distance_sum / domain_records,
        "point_to_assigned_cell_center_distance_km_max": distance_max,
        "spatial_method": (
            "Assign each valid 9-km SMAP point to the containing nearest 0.125-degree SEED "
            "cell (both coordinate offsets <= 0.0625 degrees), then average all points within "
            "each model-cell/day. Cells outside the static SEED/ELM valid-domain mask are excluded."
        ),
        "temporal_method": (
            "Exact UTC calendar-day equality with the SEED target date. Missing SMAP dates "
            "remain missing; no interpolation, filling, or nearest-date substitution is used."
        ),
        "weighting_unit": "One mean observation per model-cell/day.",
    }
    return observed_grid, count_grid, diagnostics


def parse_modis_date(description: str | None, path: Path, band: int) -> np.datetime64:
    if not description:
        raise ValueError(f"Missing MODIS band description for {path}, band {band}")
    matches = re.findall(r"(?<!\d)(20\d{6})(?!\d)", description)
    if not matches:
        raise ValueError(f"No YYYYMMDD date in MODIS description {description!r}")
    text = matches[-1]
    return np.datetime64(f"{text[:4]}-{text[4:6]}-{text[6:]}", "D")


def load_modis_to_model_grid(
    model_lat: np.ndarray,
    model_lon: np.ndarray,
    domain_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    files = sorted(MODIS_DIR.glob("MOD16A2GF_ET_2019_*.tif"))
    if len(files) != 12:
        raise FileNotFoundError(f"Expected 12 extracted 2019 MODIS files in {MODIS_DIR}; found {len(files)}")

    height, width = model_lat.shape
    lat_1d = model_lat[:, 0]
    lon_1d = longitude_180(model_lon[0, :])
    x_res = float(np.median(np.diff(lon_1d)))
    y_res = float(np.median(np.diff(lat_1d)))
    destination_transform = from_origin(
        float(lon_1d[0] - x_res / 2.0),
        float(lat_1d[-1] + y_res / 2.0),
        x_res,
        y_res,
    )

    dated_grids: list[tuple[np.datetime64, np.ndarray, str, Path, int]] = []
    raw_finite = 0
    raw_qc_excluded = 0
    quantization_error_max = 0.0
    raster_signature: dict[str, Any] | None = None
    band_scales: set[float] = set()
    band_offsets: set[float] = set()
    band_units: set[str] = set()
    member_diagnostics = []

    for path in files:
        with rasterio.open(path) as source:
            if source.crs is None or source.crs.to_epsg() != 4326:
                raise ValueError(f"MODIS raster is not EPSG:4326: {path} ({source.crs})")
            signature = {
                "shape": [source.height, source.width],
                "crs": str(source.crs),
                "transform": list(source.transform)[:6],
                "bounds": [source.bounds.left, source.bounds.bottom, source.bounds.right, source.bounds.top],
                "nodata": source.nodata,
            }
            if raster_signature is None:
                raster_signature = signature
            elif signature != raster_signature:
                raise ValueError(f"MODIS raster georeferencing differs in {path}")
            band_scales.update(float(value) for value in source.scales)
            band_offsets.update(float(value) for value in source.offsets)
            band_units.update("None" if value is None else str(value) for value in source.units)

            file_dates = []
            for band in range(1, source.count + 1):
                date = parse_modis_date(source.descriptions[band - 1], path, band)
                raw = source.read(band).astype(np.float64)
                finite = np.isfinite(raw)
                raw_finite += int(finite.sum())
                if np.any(finite):
                    quantization_error_max = max(
                        quantization_error_max,
                        float(np.max(np.abs(raw[finite] / 0.0125 - np.rint(raw[finite] / 0.0125)))),
                    )
                physical = finite & (raw >= 0.0) & (raw <= 15.0)
                raw_qc_excluded += int((finite & ~physical).sum())
                raw[~physical] = np.nan

                destination_north_to_south = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=raw,
                    destination=destination_north_to_south,
                    src_transform=source.transform,
                    src_crs=source.crs,
                    src_nodata=np.nan,
                    dst_transform=destination_transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=np.nan,
                    resampling=Resampling.average,
                    init_dest_nodata=True,
                )
                model_oriented = np.flipud(destination_north_to_south)
                model_oriented[~domain_mask] = np.nan
                dated_grids.append(
                    (date, model_oriented, str(source.descriptions[band - 1]), path, band)
                )
                file_dates.append(str(date))
            member_diagnostics.append(
                {"path": str(path), "bands": source.count, "start_dates": file_dates}
            )

    dated_grids.sort(key=lambda item: item[0])
    start_dates = np.asarray([item[0] for item in dated_grids], dtype="datetime64[D]")
    if len(start_dates) != 46 or len(np.unique(start_dates)) != len(start_dates):
        raise ValueError(f"Expected 46 unique MOD16A2GF composites; found {len(start_dates)}")
    if start_dates[0] != YEAR_START or start_dates[-1] != np.datetime64("2019-12-27", "D"):
        raise ValueError(f"Unexpected MODIS date endpoints: {start_dates[0]} to {start_dates[-1]}")
    if not np.all(np.diff(start_dates).astype(int) == 8):
        raise ValueError("MODIS composite start dates are not spaced at exact 8-day intervals")
    end_dates = np.concatenate([start_dates[1:] - np.timedelta64(1, "D"), [YEAR_END]])
    durations = (end_dates - start_dates).astype(int) + 1
    if not (np.all(durations[:-1] == 8) and durations[-1] == 5):
        raise ValueError(f"Unexpected MODIS composite durations: {durations}")
    if quantization_error_max > 1e-5:
        raise ValueError(
            "Local MODIS rates are not quantized at 0.0125 mm/day as expected from 0.1/8 scaling"
        )

    observed = np.stack([item[1] for item in dated_grids]).astype(np.float32)
    # The local rasters were pre-divided by eight (0.1 / 8 = 0.0125 quantum).
    # NASA specifies that the final regular-year composite is only five days.
    # Correct that daily rate without modifying any of the 45 eight-day bands.
    observed *= (8.0 / durations.astype(np.float32))[:, None, None]
    observed[:, ~domain_mask] = np.nan
    composite_coverage = np.sum(np.isfinite(observed), axis=(1, 2))
    if np.any(composite_coverage == 0):
        raise ValueError("At least one MODIS composite has no pixels in the valid SEED domain")

    diagnostics = {
        "product": "MODIS/Terra MOD16A2GF gap-filled evapotranspiration",
        "files": member_diagnostics,
        "raster_signature": {
            **(raster_signature or {}),
            "band_scales": sorted(band_scales),
            "band_offsets": sorted(band_offsets),
            "band_units": sorted(band_units),
        },
        "composite_count": int(len(start_dates)),
        "composite_start_min": str(start_dates[0]),
        "composite_start_max": str(start_dates[-1]),
        "composite_durations_days": durations.astype(int).tolist(),
        "raw_finite_raster_values": raw_finite,
        "raw_values_excluded_outside_0_to_15": raw_qc_excluded,
        "local_daily_rate_quantum_mm_day": 0.0125,
        "maximum_quantization_error_in_quanta": quantization_error_max,
        "final_five_day_rate_correction_factor": 8.0 / 5.0,
        "aligned_model_cell_composites": int(np.isfinite(observed).sum()),
        "covered_model_cells": int(np.any(np.isfinite(observed), axis=0).sum()),
        "composite_covered_cells_min_median_max": [
            int(np.min(composite_coverage)),
            float(np.median(composite_coverage)),
            int(np.max(composite_coverage)),
        ],
        "spatial_method": (
            "Area-average the EPSG:4326 source raster into the exact 0.125-degree SEED cell "
            "footprints using rasterio average resampling; exclude the static invalid-domain mask."
        ),
        "temporal_method": (
            "Average daily SEED endpoint predictions across each MOD16A2GF support window: "
            "45 eight-day periods and the final five-day period, before pairing."
        ),
        "unit_method": (
            "The extracted TIFF values have no embedded unit tag but are quantized at 0.0125 "
            "mm/day, exactly the MOD16 ET scale quantum 0.1 mm divided by eight. Values are "
            "consumed as pre-scaled daily rates; the final five-day composite is multiplied by 8/5."
        ),
        "weighting_unit": "One area-averaged observation per model-cell/composite.",
        "references": [MODIS_USER_GUIDE, MODIS_CONVERSION_REFERENCE],
    }
    return observed, start_dates, end_dates, diagnostics


def load_locked_prediction(
    record: dict[str, Any],
    reference_lat: np.ndarray,
    reference_lon: np.ndarray,
    reference_dates: np.ndarray,
) -> np.ndarray:
    path = ROOT / record["corrected_2019_prediction"]["path"]
    if not path.exists():
        raise FileNotFoundError(path)
    actual_hash = sha256(path)
    expected_hash = record["corrected_2019_prediction"]["sha256"]
    if actual_hash != expected_hash:
        raise ValueError(
            f"Prediction hash mismatch for {record['model_id']}: expected {expected_hash}, found {actual_hash}"
        )
    target = record["target"].lower()
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive["lat"], reference_lat):
            raise ValueError(f"Prediction latitude grid differs for {record['model_id']}")
        if not np.array_equal(archive["lon"], reference_lon):
            raise ValueError(f"Prediction longitude grid differs for {record['model_id']}")
        if not np.array_equal(archive["dates"].astype("datetime64[D]"), reference_dates):
            raise ValueError(f"Prediction dates differ for {record['model_id']}")
        values = archive[f"predicted_{target}"].astype(np.float32)
    if values.shape != (len(reference_dates), *reference_lat.shape):
        raise ValueError(f"Unexpected prediction shape for {record['model_id']}: {values.shape}")
    return values


def average_prediction_over_composites(
    daily_prediction: np.ndarray,
    daily_dates: np.ndarray,
    start_dates: np.ndarray,
    end_dates: np.ndarray,
) -> np.ndarray:
    averaged = []
    for start, end in zip(start_dates, end_dates, strict=False):
        selected = (daily_dates >= start) & (daily_dates <= end)
        expected_days = int((end - start).astype(int)) + 1
        if int(selected.sum()) != expected_days:
            raise ValueError(f"Prediction calendar does not fully cover MODIS interval {start} to {end}")
        averaged.append(np.mean(daily_prediction[selected], axis=0, dtype=np.float64).astype(np.float32))
    return np.stack(averaged)


def kge(observed: np.ndarray, predicted: np.ndarray) -> float:
    if observed.size < 2:
        return float("nan")
    observed_std = float(np.std(observed, ddof=0))
    predicted_std = float(np.std(predicted, ddof=0))
    observed_mean = float(np.mean(observed))
    if observed_std <= 0.0 or observed_mean == 0.0:
        return float("nan")
    correlation = float(np.corrcoef(observed, predicted)[0, 1])
    variability_ratio = predicted_std / observed_std
    bias_ratio = float(np.mean(predicted)) / observed_mean
    return float(
        1.0
        - np.sqrt(
            (correlation - 1.0) ** 2
            + (variability_ratio - 1.0) ** 2
            + (bias_ratio - 1.0) ** 2
        )
    )


def metrics_for(observed_grid: np.ndarray, predicted_grid: np.ndarray) -> dict[str, float | int]:
    finite = np.isfinite(observed_grid) & np.isfinite(predicted_grid)
    observed = observed_grid[finite].astype(np.float64)
    predicted = predicted_grid[finite].astype(np.float64)
    if observed.size < 2:
        raise ValueError("Fewer than two finite satellite/model pairs")
    residual = predicted - observed
    return {
        "N": int(observed.size),
        "temporal_supports": int(np.any(finite, axis=(1, 2)).sum()),
        "grid_cells": int(np.any(finite, axis=0).sum()),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "KGE": kge(observed, predicted),
        "mean_bias": float(np.mean(residual)),
        "Pearson_r": float(np.corrcoef(observed, predicted)[0, 1]),
    }


def make_density_figure(
    target: str,
    observed_grid: np.ndarray,
    predictions: dict[tuple[str, int], np.ndarray],
    metrics: dict[tuple[str, int], dict[str, float | int]],
    records: list[dict[str, Any]],
) -> tuple[list[Path], dict[str, Any]]:
    info = TARGET_INFO[target]
    low, high = info["axis_limits"]
    selected = {int(record["horizon"]): record for record in records if record["target"] == target}
    panel_diagnostics: dict[str, Any] = {}

    configure_style()
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("white")
    # Figure 7 uses a dedicated strip below each SMAP panel so the statistics
    # never obscure the density field.  Keep the MODIS layout unchanged because
    # that separate figure is outside the scope of this revision.
    if target == "SM":
        fig = plt.figure(figsize=(7.35, 3.28), layout="constrained")
        grid = fig.add_gridspec(2, 3, height_ratios=(1.0, 0.18), hspace=0.025)
        axes = np.array([fig.add_subplot(grid[0, panel]) for panel in range(3)])
        statistics_axes = np.array(
            [fig.add_subplot(grid[1, panel]) for panel in range(3)]
        )
        for statistics_axis in statistics_axes:
            statistics_axis.set_axis_off()
    else:
        fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.92), layout="constrained")
        statistics_axes = np.full(3, None, dtype=object)
    density_hexbins = []
    statistics_artists = []

    for panel, horizon in enumerate(HORIZONS):
        axis = axes[panel]
        predicted_grid = predictions[(target, horizon)]
        finite = np.isfinite(observed_grid) & np.isfinite(predicted_grid)
        observed = observed_grid[finite].astype(float)
        predicted = predicted_grid[finite].astype(float)
        in_bounds = (
            (observed >= low)
            & (observed <= high)
            & (predicted >= low)
            & (predicted <= high)
        )
        handle = axis.hexbin(
            observed[in_bounds],
            predicted[in_bounds],
            gridsize=int(info["bins"]),
            extent=(low, high, low, high),
            mincnt=1,
            cmap=cmap,
            linewidths=0.0,
            rasterized=True,
            zorder=2,
        )
        density_hexbins.append(handle)
        axis.plot([low, high], [low, high], color=INK, linestyle="--", linewidth=0.75, zorder=3)
        axis.set(xlim=(low, high), ylim=(low, high))
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, color=GRID, linewidth=0.45, alpha=0.55)
        axis.set_axisbelow(True)
        architecture = ARCHITECTURE_LABELS.get(
            selected[horizon]["architecture"], selected[horizon]["architecture"]
        )
        axis.set_title(
            f"({PANEL_LETTERS[panel]})  {horizon}-day lead\n{architecture}",
            pad=4.0,
            linespacing=1.05,
        )
        values = metrics[(target, horizon)]
        if target == "SM":
            statistics_artist = statistics_axes[panel].text(
                0.5,
                0.53,
                f"RMSE = {values['RMSE']:.3f}  |  KGE = {values['KGE']:.3f}  |  "
                f"r = {values['Pearson_r']:.3f}\n"
                f"N = {values['N']:,}; shown = {int(in_bounds.sum()):,}",
                transform=statistics_axes[panel].transAxes,
                ha="center",
                va="center",
                fontsize=6.35,
                color=INK,
                linespacing=1.12,
                bbox={
                    "boxstyle": "round,pad=0.30",
                    "facecolor": "white",
                    "edgecolor": GRID,
                    "linewidth": 0.55,
                    "alpha": 1.0,
                },
            )
            statistics_artists.append(statistics_artist)
        else:
            axis.text(
                0.035,
                0.965,
                f"RMSE = {values['RMSE']:.3f}\nKGE = {values['KGE']:.3f}\n"
                f"r = {values['Pearson_r']:.3f}\n"
                f"N = {values['N']:,}; shown = {int(in_bounds.sum()):,}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=6.55,
                color=INK,
                linespacing=1.14,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "white",
                    "edgecolor": GRID,
                    "linewidth": 0.55,
                    "alpha": 0.94,
                },
            )
        panel_diagnostics[PANEL_LETTERS[panel]] = {
            "target": target,
            "horizon_days": horizon,
            "model_id": selected[horizon]["model_id"],
            "architecture": selected[horizon]["architecture"],
            "metrics_all_finite_pairs": values,
            "display": {
                "axis_min": low,
                "axis_max": high,
                "paired_finite": int(len(observed)),
                "in_bounds": int(in_bounds.sum()),
                "out_of_bounds_union": int((~in_bounds).sum()),
                "observed_underflow": int((observed < low).sum()),
                "observed_overflow": int((observed > high).sum()),
                "prediction_underflow": int((predicted < low).sum()),
                "prediction_overflow": int((predicted > high).sum()),
                "retained_percent": float(100.0 * in_bounds.sum() / len(observed)),
                "statistics_annotation_location": (
                    "dedicated strip below the data axes" if target == "SM" else "inside axes"
                ),
            },
        }

    fig.suptitle(
        f"SEED predictions versus {info['source']} {target} ({YEAR} satellite benchmark)",
        fontsize=9.4,
        fontweight="semibold",
        color=INK,
    )
    fig.supxlabel(f"Satellite-observed {target} ({info['unit_label']})", fontsize=8.2, color=INK)
    fig.supylabel(f"SEED-predicted {target} ({info['unit_label']})", fontsize=8.2, color=INK)

    maximum_count = max(
        int(np.max(hexbin.get_array())) for hexbin in density_hexbins if hexbin.get_array().size
    )
    maximum_log = max(1.0, float(math.log10(maximum_count)))
    norm = mcolors.LogNorm(vmin=1.0, vmax=float(maximum_count))
    for density_hexbin in density_hexbins:
        density_hexbin.set_norm(norm)
    colorbar = fig.colorbar(
        density_hexbins[-1],
        ax=list(axes),
        orientation="vertical",
        fraction=0.025,
        pad=0.018,
    )
    tick_positions = [10**power for power in range(math.floor(maximum_log) + 1)]
    tick_labels = [f"{position:,}" for position in tick_positions]
    if maximum_count not in tick_positions:
        tick_positions.append(maximum_count)
        tick_labels.append(f"{maximum_count:,}")
    colorbar.set_ticks(tick_positions)
    colorbar.set_ticklabels(tick_labels)
    colorbar.set_label("Aligned pairs per bin (log scale)")
    colorbar.ax.tick_params(labelsize=7.0)

    if target == "SM":
        # Check annotation bounds in renderer coordinates.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        figure_bounds = fig.bbox
        for panel, (axis, artist) in enumerate(zip(axes, statistics_artists, strict=False)):
            plot_bounds = axis.get_window_extent(renderer=renderer)
            text_bounds = artist.get_window_extent(renderer=renderer)
            if text_bounds.overlaps(plot_bounds):
                raise ValueError(
                    f"Figure 7 statistics overlap panel {PANEL_LETTERS[panel]} data axes"
                )
            if (
                text_bounds.x0 < figure_bounds.x0
                or text_bounds.y0 < figure_bounds.y0
                or text_bounds.x1 > figure_bounds.x1
                or text_bounds.y1 > figure_bounds.y1
            ):
                raise ValueError(
                    f"Figure 7 statistics leave the canvas in panel {PANEL_LETTERS[panel]}"
                )

    outputs = []
    for extension in ("png", "pdf"):
        output = FIGURE_DIR / f"{info['figure_name']}.{extension}"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=600, facecolor="white")
        outputs.append(output)
    plt.close(fig)
    return outputs, {
        "density_method": "matplotlib hexbin",
        "hexbin_gridsize": int(info["bins"]),
        "shared_axis_limits": [low, high],
        "shared_color_scale_log10_max": maximum_log,
        "maximum_bin_count": maximum_count,
        "reference_line": "dashed 1:1 line; not a fitted regression",
        "panels": panel_diagnostics,
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    global ROOT, OUT_ROOT, FIGURE_DIR, DATA_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    ROOT, OUT_ROOT = args.input_root.resolve(), args.output.resolve()
    FIGURE_DIR, DATA_DIR = OUT_ROOT / "figures", OUT_ROOT / "data"
    global SMAP_DIR, MODIS_DIR, SMAP_ARCHIVE, MODIS_ARCHIVE, DIAGNOSTIC_DIR
    SMAP_DIR = ROOT / "satellite_validation/data/smap_2019"
    MODIS_DIR = ROOT / "satellite_validation/data/modis_2019"
    SMAP_ARCHIVE, MODIS_ARCHIVE = ROOT / "SMAP_Archive.zip", ROOT / "Archive.zip"
    DIAGNOSTIC_DIR = OUT_ROOT / "diagnostics"
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

    selection_manifest, records = load_selected_records()
    model_lat, model_lon, model_dates, domain_mask = load_reference_grid(records[0])
    print(
        f"[grid] shape={model_lat.shape}, valid cells={int(domain_mask.sum())}, "
        f"lat={model_lat.min():.4f}..{model_lat.max():.4f}, "
        f"lon={longitude_180(model_lon).min():.4f}..{longitude_180(model_lon).max():.4f}",
        flush=True,
    )

    smap_observed, smap_counts, smap_diagnostics = load_smap_to_model_grid(
        model_lat, model_lon, domain_mask
    )
    print(
        f"[SMAP] {smap_diagnostics['aligned_model_cell_days']:,} aligned model-cell-days",
        flush=True,
    )
    modis_observed, modis_start_dates, modis_end_dates, modis_diagnostics = (
        load_modis_to_model_grid(model_lat, model_lon, domain_mask)
    )
    print(
        f"[MODIS] {modis_diagnostics['aligned_model_cell_composites']:,} "
        "aligned model-cell-composites",
        flush=True,
    )

    predictions: dict[tuple[str, int], np.ndarray] = {}
    metrics: dict[tuple[str, int], dict[str, float | int]] = {}
    prediction_hashes = []
    for record in sorted(records, key=lambda item: (item["target"], int(item["horizon"]))):
        target = record["target"]
        horizon = int(record["horizon"])
        daily_prediction = load_locked_prediction(
            record, model_lat, model_lon, model_dates
        )
        if target == "ET":
            aligned_prediction = average_prediction_over_composites(
                daily_prediction, model_dates, modis_start_dates, modis_end_dates
            )
            observed = modis_observed
        else:
            aligned_prediction = daily_prediction
            observed = smap_observed
        aligned_prediction[:, ~domain_mask] = np.nan
        predictions[(target, horizon)] = aligned_prediction
        metrics[(target, horizon)] = metrics_for(observed, aligned_prediction)
        prediction_hashes.append(
            {
                "target": target,
                "horizon_days": horizon,
                "model_id": record["model_id"],
                "architecture": record["architecture"],
                "path": record["corrected_2019_prediction"]["path"],
                "sha256_verified": record["corrected_2019_prediction"]["sha256"],
            }
        )
        print(
            f"[{target} {horizon:>2}d] N={metrics[(target, horizon)]['N']:,} "
            f"RMSE={metrics[(target, horizon)]['RMSE']:.6f} "
            f"KGE={metrics[(target, horizon)]['KGE']:.6f} "
            f"r={metrics[(target, horizon)]['Pearson_r']:.6f}",
            flush=True,
        )

    aligned_arrays_path = DATA_DIR / "aligned_satellite_model_arrays_2019.npz"
    np.savez_compressed(
        aligned_arrays_path,
        model_lat=model_lat.astype(np.float32),
        model_lon=model_lon.astype(np.float32),
        model_valid_domain=domain_mask,
        smap_dates=YEAR_DATES,
        smap_observed_sm=smap_observed,
        smap_source_counts=smap_counts,
        smap_predicted_sm_7=predictions[("SM", 7)],
        smap_predicted_sm_30=predictions[("SM", 30)],
        smap_predicted_sm_90=predictions[("SM", 90)],
        modis_start_dates=modis_start_dates,
        modis_end_dates=modis_end_dates,
        modis_observed_et=modis_observed,
        modis_predicted_et_7=predictions[("ET", 7)],
        modis_predicted_et_30=predictions[("ET", 30)],
        modis_predicted_et_90=predictions[("ET", 90)],
    )

    metrics_rows = []
    for target, horizon in sorted(metrics):
        record = next(
            item
            for item in records
            if item["target"] == target and int(item["horizon"]) == horizon
        )
        metrics_rows.append(
            {
                "target": target,
                "satellite": TARGET_INFO[target]["source"],
                "horizon_days": horizon,
                "model_id": record["model_id"],
                "architecture": record["architecture"],
                "support_unit": TARGET_INFO[target]["support_label"],
                **metrics[(target, horizon)],
            }
        )
    metrics_path = DATA_DIR / "satellite_metrics.csv"
    write_csv(
        metrics_path,
        metrics_rows,
        [
            "target",
            "satellite",
            "horizon_days",
            "model_id",
            "architecture",
            "support_unit",
            "N",
            "temporal_supports",
            "grid_cells",
            "RMSE",
            "KGE",
            "mean_bias",
            "Pearson_r",
        ],
    )

    alignment_path = DIAGNOSTIC_DIR / "alignment_diagnostics.json"
    alignment = {
        "model_grid": {
            "shape": list(model_lat.shape),
            "resolution_degrees": 0.125,
            "valid_domain_cells": int(domain_mask.sum()),
            "latitude_range": [float(model_lat.min()), float(model_lat.max())],
            "longitude_range_180": [
                float(longitude_180(model_lon).min()),
                float(longitude_180(model_lon).max()),
            ],
        },
        "SMAP": smap_diagnostics,
        "MODIS": modis_diagnostics,
    }
    alignment_path.write_text(json.dumps(alignment, indent=2) + "\n")

    figure_paths: list[Path] = []
    figure_diagnostics: dict[str, Any] = {}
    for target, observed in (("ET", modis_observed), ("SM", smap_observed)):
        outputs, diagnostics = make_density_figure(
            target, observed, predictions, metrics, records
        )
        figure_paths.extend(outputs)
        figure_diagnostics[target] = diagnostics

    provenance = {
        "schema": "seed.satellite_prediction_density_2019.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_period": [str(YEAR_START), str(YEAR_END)],
        "evaluation_role": (
            "External satellite observation-source benchmark using the six models selected on "
            "2019 ELM validation metrics; satellite observations were not used for model selection."
        ),
        "prediction_semantics": "One endpoint grid map at lead day K, indexed by target date.",
        "alignment_rule": (
            "No value is evaluated or plotted until satellite and model data share the same valid "
            "SEED cell footprint and the same observation support interval."
        ),
        "limitations": [
            "External observational benchmark during the 2019 ELM model-selection year.",
            "Model-cell/time pairs are spatially and serially correlated and are not statistically independent samples; no uncertainty interval is claimed.",
            "SMAP measures near-surface microwave soil moisture, while the SEED target is the ELM surface-layer soil-moisture state; depth and retrieval physics are not identical.",
            "The provided MODIS TIFFs contain no unit tag. Their 0.0125 quantization identifies preprocessing as the documented 0.1 scale divided by eight; the final five-day period is explicitly corrected by 8/5.",
            "Metrics use every finite aligned pair, including raw negative SEED ET predictions and values outside fixed display limits.",
        ],
        "selection_manifest": {
            "path": str(SELECTION_MANIFEST),
            "schema": selection_manifest.get("schema"),
            "status": selection_manifest.get("status"),
            "sha256": sha256(SELECTION_MANIFEST),
        },
        "inputs": {
            "SMAP_archive": {
                "path": str(SMAP_ARCHIVE),
                "bytes": SMAP_ARCHIVE.stat().st_size,
                "sha256": sha256(SMAP_ARCHIVE),
                "extracted_2019_directory": str(SMAP_DIR),
            },
            "MODIS_archive": {
                "path": str(MODIS_ARCHIVE),
                "bytes": MODIS_ARCHIVE.stat().st_size,
                "sha256": sha256(MODIS_ARCHIVE),
                "extracted_2019_directory": str(MODIS_DIR),
            },
            "models": prediction_hashes,
            "generator": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256(Path(__file__).resolve()),
            },
        },
        "alignment": alignment,
        "metrics": metrics_rows,
        "figure_method": {
            "template": str(
                REPO / "scripts" / "analysis" / "insitu_2019.py"
            ),
            "density": "Non-spatial Matplotlib hexbin density using all aligned support pairs.",
            "color": "viridis with a shared target-specific logarithmic count scale",
            "metrics_scope": "all finite aligned pairs, including points outside display bounds",
            "panels": figure_diagnostics,
        },
        "outputs": {
            "figures": [
                {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in figure_paths
            ],
            "metrics": {
                "path": str(metrics_path),
                "bytes": metrics_path.stat().st_size,
                "sha256": sha256(metrics_path),
            },
            "aligned_arrays": {
                "path": str(aligned_arrays_path),
                "bytes": aligned_arrays_path.stat().st_size,
                "sha256": sha256(aligned_arrays_path),
            },
            "alignment_diagnostics": {
                "path": str(alignment_path),
                "bytes": alignment_path.stat().st_size,
                "sha256": sha256(alignment_path),
            },
        },
    }
    manifest_path = OUT_ROOT / "satellite_validation_manifest.json"
    manifest_path.write_text(json.dumps(provenance, indent=2) + "\n")

    print("Generated:")
    for path in figure_paths:
        print(path)
    print(metrics_path)
    print(aligned_arrays_path)
    print(alignment_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
