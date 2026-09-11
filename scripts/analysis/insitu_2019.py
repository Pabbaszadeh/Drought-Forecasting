#!/usr/bin/env python3
"""Compare 2019 SEED endpoints with station observations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/seed_insitu_validation_mpl")

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("SEED_INPUT_ROOT", REPO / "data" / "raw"))
OUT_ROOT = Path(os.environ.get("SEED_ANALYSIS_OUTPUT", REPO / "outputs" / "insitu_2019"))
FIGURE_DIR = OUT_ROOT / "figures"
DATA_DIR = OUT_ROOT / "data"

AMERIFLUX_ARCHIVE = ROOT / "AmeriFlux_ET.zip"
SCAN_ARCHIVE = ROOT / "SCAN_SM.zip"
SELECTION_MANIFEST = (
    REPO / "configs" / "evaluation" / "observations_2019.json"
)

YEAR = 2019
HORIZONS = (7, 30, 90)
PANEL_LETTERS = "abc"
ARCHITECTURE_LABELS = {
    "autoregressive": "Autoregressive",
    "encdec": "Encoder–decoder",
    "seq2seq": "Sequence-to-map",
}
TARGET_INFO = {
    "ET": {
        "source": "AmeriFlux",
        "unit_label": r"mm day$^{-1}$",
        "axis_limits": (0.0, 10.0),
        "bins": 180,
        "figure_name": "seed_vs_ameriflux_et_density_2019",
    },
    "SM": {
        "source": "SCAN",
        "unit_label": r"m$^3$ m$^{-3}$",
        "axis_limits": (0.0, 0.60),
        "bins": 180,
        "figure_name": "seed_vs_scan_sm_density_2019",
    },
}

INK = "#17212B"
GRID = "#D8DEE3"

XLSX_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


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


def _column_index(cell_reference: str) -> int:
    letters = "".join(c for c in cell_reference if c.isalpha())
    value = 0
    for letter in letters:
        value = value * 26 + ord(letter.upper()) - ord("A") + 1
    return value - 1


def parse_xlsx_first_sheet(payload: bytes) -> list[list[str]]:
    """Read simple cell values from sheet 1 without an openpyxl dependency."""
    with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            for item in root.findall("a:si", XLSX_NS):
                shared.append(
                    "".join(
                        node.text or ""
                        for node in item.iter(f"{{{XLSX_NS['a']}}}t")
                    )
                )
        sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        parsed: list[list[str]] = []
        for row in sheet.findall(".//a:row", XLSX_NS):
            cells: dict[int, str] = {}
            for cell in row.findall("a:c", XLSX_NS):
                index = _column_index(cell.attrib.get("r", "A1"))
                kind = cell.attrib.get("t")
                value_node = cell.find("a:v", XLSX_NS)
                value = "" if value_node is None else (value_node.text or "")
                if kind == "s" and value:
                    value = shared[int(value)]
                elif kind == "inlineStr":
                    value = "".join(
                        node.text or ""
                        for node in cell.iter(f"{{{XLSX_NS['a']}}}t")
                    )
                cells[index] = value
            if cells:
                parsed.append([cells.get(i, "") for i in range(max(cells) + 1)])
        return parsed


def load_ameriflux_coordinates(archive: zipfile.ZipFile) -> dict[str, tuple[float, float]]:
    rows = parse_xlsx_first_sheet(archive.read("AmeriFlux stations coordinates.xlsx"))
    coordinates: dict[str, tuple[float, float]] = {}
    for row in rows[1:]:
        if len(row) >= 3 and row[0].strip():
            coordinates[row[0].strip()] = (float(row[1]), float(row[2]))
    return coordinates


def load_scan_coordinates(archive: zipfile.ZipFile) -> dict[str, tuple[float, float]]:
    payload = archive.read("Station ID.docx")
    with zipfile.ZipFile(io.BytesIO(payload)) as document:
        root = ET.fromstring(document.read("word/document.xml"))
    paragraphs = []
    for paragraph in root.iter(WORD_NS + "p"):
        text = "".join(node.text or "" for node in paragraph.iter(WORD_NS + "t")).strip()
        if text:
            paragraphs.append(text)
    if paragraphs[:3] != ["Station ID", "Latitude", "Longitude"]:
        raise ValueError("Unexpected SCAN coordinate document structure")
    values = paragraphs[3:]
    if len(values) % 3:
        raise ValueError("SCAN coordinate document does not contain station/latitude/longitude triplets")
    return {
        values[i]: (float(values[i + 1]), float(values[i + 2]))
        for i in range(0, len(values), 3)
    }


def load_ameriflux_et() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load daily AmeriFlux corrected latent heat and convert it to ET."""
    frames: list[pd.DataFrame] = []
    source_files: list[str] = []
    negative_values_clamped = 0
    upper_qc_excluded = 0
    upper_qc_exclusions: list[dict[str, Any]] = []
    with zipfile.ZipFile(AMERIFLUX_ARCHIVE) as archive:
        coordinates = load_ameriflux_coordinates(archive)
        members = sorted(
            name
            for name in archive.namelist()
            if name.endswith(".csv") and not name.startswith("__MACOSX/")
        )
        for member in members:
            match = re.match(r"US-(.+?)_LE_CORR_daily", Path(member).name)
            if match is None:
                continue
            station = match.group(1)
            if station not in coordinates:
                raise KeyError(f"No coordinates for AmeriFlux station {station}")
            raw = pd.read_csv(io.BytesIO(archive.read(member)))
            if raw.shape[1] < 2:
                continue
            dates = pd.to_datetime(raw.iloc[:, 0], errors="coerce", format="mixed")
            latent_heat = pd.to_numeric(raw.iloc[:, 1], errors="coerce")
            selected = (dates.dt.year == YEAR) & latent_heat.notna() & (latent_heat > -9000.0)
            if not selected.any():
                continue
            values = latent_heat[selected].to_numpy(dtype=float) * 86400.0 / 2.45e6
            negative_values_clamped += int((values < 0.0).sum())
            values = np.maximum(values, 0.0)
            plausible = values <= 15.0
            upper_qc_excluded += int((~plausible).sum())
            all_selected_dates = dates[selected].to_numpy(dtype="datetime64[D]")
            selected_latent_heat = latent_heat[selected].to_numpy(dtype=float)
            for date, et_value, le_value in zip(
                all_selected_dates[~plausible],
                values[~plausible],
                selected_latent_heat[~plausible], strict=False,
            ):
                upper_qc_exclusions.append(
                    {
                        "station_id": station,
                        "date": str(date),
                        "latent_heat_W_m-2": float(le_value),
                        "converted_ET_mm_day-1": float(et_value),
                    }
                )
            selected_dates = all_selected_dates[plausible]
            values = values[plausible]
            latitude, longitude = coordinates[station]
            frames.append(
                pd.DataFrame(
                    {
                        "date": selected_dates,
                        "station_id": station,
                        "station_lat": latitude,
                        "station_lon": longitude,
                        "observed": values,
                    }
                )
            )
            source_files.append(member)
    if not frames:
        raise RuntimeError("No 2019 AmeriFlux observations were found")
    observations = pd.concat(frames, ignore_index=True)
    observations = (
        observations.groupby(["date", "station_id", "station_lat", "station_lon"], as_index=False)[
            "observed"
        ].mean()
        .sort_values(["date", "station_id"])
        .reset_index(drop=True)
    )
    diagnostics = {
        "source_files": source_files,
        "stations": int(observations.station_id.nunique()),
        "station_days": int(len(observations)),
        "date_min": str(observations.date.min().date()),
        "date_max": str(observations.date.max().date()),
        "conversion": "ET [mm/day] = daily corrected latent heat [W/m2] * 86400 / 2.45e6",
        "qc": {
            "missing_rule": "non-numeric values and sentinels <= -9000 excluded",
            "negative_rule": "negative converted ET set to zero to match the nonnegative SEED ET target",
            "negative_values_clamped": negative_values_clamped,
            "retained_exact_zero_values": int((observations.observed == 0.0).sum()),
            "upper_rule": "converted ET > 15 mm/day excluded as physically implausible daily values",
            "upper_qc_excluded": upper_qc_excluded,
            "upper_qc_exclusions": upper_qc_exclusions,
        },
    }
    return observations, diagnostics


def load_scan_sm() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load curated SCAN 2-inch SM, the closest sensor to SEED's 6.23-cm layer."""
    frames: list[pd.DataFrame] = []
    source_files: list[str] = []
    blank_or_invalid = 0
    duplicate_rows_collapsed = 0
    raw_zero_values_by_station: dict[str, int] = {}
    with zipfile.ZipFile(SCAN_ARCHIVE) as archive:
        coordinates = load_scan_coordinates(archive)
        members = sorted(
            name
            for name in archive.namelist()
            if re.fullmatch(r"(\d+)/SM_\1\.xlsx", name)
        )
        for member in members:
            station = member.split("/", 1)[0]
            if station not in coordinates:
                raise KeyError(f"No coordinates for SCAN station {station}")
            rows = parse_xlsx_first_sheet(archive.read(member))
            if not rows or rows[0][:3] != ["Date", "SM_2inch", "SM_4inch"]:
                raise ValueError(f"Unexpected curated SCAN workbook columns in {member}")
            table = pd.DataFrame(rows[1:], columns=rows[0])
            serial_dates = pd.to_numeric(table["Date"], errors="coerce")
            table["date"] = pd.to_datetime(
                serial_dates, unit="D", origin="1899-12-30", errors="coerce"
            )
            table["observed"] = pd.to_numeric(table["SM_2inch"], errors="coerce")
            rows_in_year = int((table.date.dt.year == YEAR).sum())
            table = table.loc[table.date.dt.year == YEAR, ["date", "observed"]]
            table = table.groupby("date", as_index=False)["observed"].mean()
            duplicate_rows_collapsed += rows_in_year - len(table)
            valid = table.observed.notna() & (table.observed >= 0.0) & (table.observed <= 1.0)
            blank_or_invalid += int((~valid).sum())
            table = table.loc[valid]
            latitude, longitude = coordinates[station]
            frames.append(
                pd.DataFrame(
                    {
                        "date": table.date.to_numpy(dtype="datetime64[D]"),
                        "station_id": station,
                        "station_lat": latitude,
                        "station_lon": longitude,
                        "observed": table.observed.to_numpy(dtype=float),
                    }
                )
            )
            source_files.append(member)
        for member in sorted(archive.namelist()):
            match = re.search(rf"^(\d+)/\1_SMS_YEAR={YEAR}(?:-\d+)?\.csv$", member)
            if match is None:
                continue
            lines = archive.read(member).decode("utf-8-sig", errors="replace").splitlines()
            header_index = next(
                (index for index, line in enumerate(lines) if line.startswith("Site Id,Date,")),
                None,
            )
            if header_index is None:
                continue
            raw_table = pd.read_csv(io.StringIO("\n".join(lines[header_index:])))
            sensor_columns = [
                column
                for column in raw_table
                if re.search(r"SMS\.I-1:-2(?:\s|\()", column)
            ]
            if len(sensor_columns) != 1:
                continue
            raw_dates = pd.to_datetime(
                raw_table["Date"], errors="coerce", format="mixed"
            )
            raw_percent = pd.to_numeric(raw_table[sensor_columns[0]], errors="coerce")
            count = int(((raw_dates.dt.year == YEAR) & (raw_percent == 0.0)).sum())
            if count:
                raw_zero_values_by_station[match.group(1)] = count
    if not frames:
        raise RuntimeError("No 2019 SCAN observations were found")
    observations = pd.concat(frames, ignore_index=True)
    observations = (
        observations.groupby(["date", "station_id", "station_lat", "station_lon"], as_index=False)[
            "observed"
        ].mean()
        .sort_values(["date", "station_id"])
        .reset_index(drop=True)
    )
    diagnostics = {
        "source_files": source_files,
        "stations": int(observations.station_id.nunique()),
        "station_days": int(len(observations)),
        "date_min": str(observations.date.min().date()),
        "date_max": str(observations.date.max().date()),
        "sensor": "curated SM_2inch (source SMS.I-1:-2; 2-inch/5.08-cm volumetric soil moisture probe)",
        "depth_match": "2-inch probe is the closest available SCAN depth to the SEED/ELM ~6.23-cm target layer",
        "conversion": "curated workbook values are already converted from percent to m3/m3",
        "temporal_support_caveat": "source SMS.I-1 is an instantaneous daily entry, compared here with the daily SEED endpoint",
        "qc": {
            "source": "one curated SM_<station>.xlsx workbook per station",
            "valid_range": "0 to 1 m3/m3 inclusive",
            "blank_or_invalid_dates_excluded": blank_or_invalid,
            "duplicate_rows_collapsed_by_finite_date_mean": duplicate_rows_collapsed,
            "retained_exact_zero_values": int((observations.observed == 0.0).sum()),
            "upstream_curation_note": (
                "curated workbooks contain no exact-zero 2019 values; raw yearly CSV zeros "
                "are blank in the curated series"
            ),
            "raw_2019_zero_values_blank_in_curated_workbooks": raw_zero_values_by_station,
            "fallback_depths_used": False,
        },
    }
    return observations, diagnostics


def haversine_km(
    latitude: float, longitude: float, grid_latitude: np.ndarray, grid_longitude: np.ndarray
) -> np.ndarray:
    station_lat = np.deg2rad(latitude)
    station_lon = np.deg2rad(longitude)
    lat = np.deg2rad(grid_latitude.astype(float))
    lon = np.deg2rad(grid_longitude.astype(float))
    delta_lat = lat - station_lat
    delta_lon = lon - station_lon
    a = np.sin(delta_lat / 2.0) ** 2 + np.cos(station_lat) * np.cos(lat) * np.sin(delta_lon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def station_grid_map(observations: pd.DataFrame, lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    stations = observations[["station_id", "station_lat", "station_lon"]].drop_duplicates()
    rows = []
    for station in stations.itertuples(index=False):
        station_lon_360 = station.station_lon % 360.0
        distance = haversine_km(station.station_lat, station_lon_360, lat, lon)
        grid_row, grid_col = np.unravel_index(int(np.nanargmin(distance)), distance.shape)
        rows.append(
            {
                "station_id": station.station_id,
                "grid_row": int(grid_row),
                "grid_col": int(grid_col),
                "grid_lat": float(lat[grid_row, grid_col]),
                "grid_lon": float(((lon[grid_row, grid_col] + 180.0) % 360.0) - 180.0),
                "distance_km": float(distance[grid_row, grid_col]),
            }
        )
    mapping = pd.DataFrame(rows)
    if (mapping.distance_km > 20.0).any():
        rejected = mapping.loc[mapping.distance_km > 20.0, ["station_id", "distance_km"]]
        raise ValueError(f"Station farther than 20 km from SEED grid: {rejected.to_dict('records')}")
    return mapping


def aggregate_to_gridcell_day(frame: pd.DataFrame) -> pd.DataFrame:
    """Average co-located stations so each model grid-cell/date has one weight."""
    return (
        frame.groupby(
            ["date", "grid_row", "grid_col", "grid_lat", "grid_lon"], as_index=False
        )
        .agg(
            observed=("observed", "mean"),
            station_id=(
                "station_id",
                lambda values: "|".join(sorted(set(str(value) for value in values))),
            ),
            source_station_count=("station_id", "nunique"),
            station_lat=("station_lat", "mean"),
            station_lon=("station_lon", "mean"),
            distance_km=("distance_km", "max"),
        )
        .sort_values(["date", "grid_row", "grid_col"])
        .reset_index(drop=True)
    )


def load_selected_records() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with SELECTION_MANIFEST.open() as handle:
        manifest = json.load(handle)
    records = [record for record in manifest["records"] if record["target"] in TARGET_INFO]
    if len(records) != 6:
        raise ValueError(f"Expected six locked records; found {len(records)}")
    key_counts = defaultdict(int)
    for record in records:
        key_counts[(record["target"], int(record["horizon"]))] += 1
    expected = {(target, horizon) for target in TARGET_INFO for horizon in HORIZONS}
    if set(key_counts) != expected or any(value != 1 for value in key_counts.values()):
        raise ValueError(f"Locked records do not cover one model per target/lead: {dict(key_counts)}")
    return manifest, records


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


def pair_predictions(
    observations_by_target: dict[str, pd.DataFrame], records: list[dict[str, Any]]
) -> tuple[dict[tuple[str, int], pd.DataFrame], dict[str, pd.DataFrame]]:
    reference_path = ROOT / records[0]["corrected_2019_prediction"]["path"]
    with np.load(reference_path, allow_pickle=False) as reference:
        reference_lat = reference["lat"].astype(float)
        reference_lon = reference["lon"].astype(float)
    mappings = {
        target: station_grid_map(observations, reference_lat, reference_lon)
        for target, observations in observations_by_target.items()
    }
    paired: dict[tuple[str, int], pd.DataFrame] = {}
    for record in sorted(records, key=lambda item: (item["target"], int(item["horizon"]))):
        target = record["target"]
        horizon = int(record["horizon"])
        path = ROOT / record["corrected_2019_prediction"]["path"]
        if not path.exists():
            raise FileNotFoundError(path)
        expected_hash = record["corrected_2019_prediction"]["sha256"]
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Prediction archive hash mismatch for {record['model_id']}: "
                f"expected {expected_hash}, found {actual_hash}"
            )
        with np.load(path, allow_pickle=False) as prediction_file:
            if not (
                np.array_equal(prediction_file["lat"], reference_lat)
                and np.array_equal(prediction_file["lon"], reference_lon)
            ):
                raise ValueError(f"Prediction grid differs for {record['model_id']}")
            dates = prediction_file["dates"].astype("datetime64[D]")
            if len(np.unique(dates)) != len(dates):
                raise ValueError(f"Duplicate prediction dates in {path}")
            date_lookup = {date: index for index, date in enumerate(dates)}
            values = prediction_file[f"predicted_{target.lower()}"].astype(float)
            frame = observations_by_target[target].merge(
                mappings[target], on="station_id", validate="many_to_one"
            )
            frame = aggregate_to_gridcell_day(frame)
            frame["date"] = frame.date.to_numpy(dtype="datetime64[D]")
            frame["date_index"] = frame.date.map(date_lookup)
            frame = frame.loc[frame.date_index.notna()].copy()
            date_indices = frame.date_index.to_numpy(dtype=int)
            grid_rows = frame.grid_row.to_numpy(dtype=int)
            grid_cols = frame.grid_col.to_numpy(dtype=int)
            frame["predicted"] = values[date_indices, grid_rows, grid_cols]
            frame["target"] = target
            frame["horizon_days"] = horizon
            frame["model_id"] = record["model_id"]
            frame["architecture"] = record["architecture"]
            frame["prediction_source"] = str(path)
            frame = frame.loc[np.isfinite(frame.observed) & np.isfinite(frame.predicted)].copy()
            paired[(target, horizon)] = frame.reset_index(drop=True)
    return paired, mappings


def metrics_for(frame: pd.DataFrame) -> dict[str, float | int]:
    observed = frame.observed.to_numpy(dtype=float)
    predicted = frame.predicted.to_numpy(dtype=float)
    residual = predicted - observed
    source_stations = {
        station
        for station_group in frame.station_id.astype(str)
        for station in station_group.split("|")
    }
    return {
        "N": int(len(frame)),
        "source_stations": len(source_stations),
        "grid_cells": int(frame[["grid_row", "grid_col"]].drop_duplicates().shape[0]),
        "RMSE": float(np.sqrt(np.mean(residual**2))),
        "KGE": kge(observed, predicted),
        "mean_bias": float(np.mean(residual)),
        "Pearson_r": float(np.corrcoef(observed, predicted)[0, 1]),
    }


def make_density_figure(
    target: str, paired: dict[tuple[str, int], pd.DataFrame], records: list[dict[str, Any]]
) -> tuple[list[Path], dict[str, Any]]:
    info = TARGET_INFO[target]
    low, high = info["axis_limits"]
    panel_diagnostics: dict[str, Any] = {}
    selected = {int(record["horizon"]): record for record in records if record["target"] == target}
    for panel, horizon in enumerate(HORIZONS):
        frame = paired[(target, horizon)]
        observed = frame.observed.to_numpy(dtype=float)
        predicted = frame.predicted.to_numpy(dtype=float)
        in_bounds = (
            (observed >= low)
            & (observed <= high)
            & (predicted >= low)
            & (predicted <= high)
        )
        metrics = metrics_for(frame)
        panel_diagnostics[PANEL_LETTERS[panel]] = {
            "target": target,
            "horizon_days": horizon,
            "model_id": selected[horizon]["model_id"],
            "architecture": selected[horizon]["architecture"],
            "metrics_all_finite_pairs": metrics,
            "display": {
                "axis_min": low,
                "axis_max": high,
                "paired_finite": int(len(frame)),
                "in_bounds": int(in_bounds.sum()),
                "out_of_bounds_union": int((~in_bounds).sum()),
                "observed_underflow": int((observed < low).sum()),
                "observed_overflow": int((observed > high).sum()),
                "prediction_underflow": int((predicted < low).sum()),
                "prediction_overflow": int((predicted > high).sum()),
                "retained_percent": float(100.0 * in_bounds.sum() / len(frame)),
            },
        }

    configure_style()
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("white")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), layout="constrained")
    handle = None
    density_hexbins = []
    for panel, horizon in enumerate(HORIZONS):
        axis = axes[panel]
        frame = paired[(target, horizon)]
        observed = frame.observed.to_numpy(dtype=float)
        predicted = frame.predicted.to_numpy(dtype=float)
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
        architecture = ARCHITECTURE_LABELS.get(selected[horizon]["architecture"], selected[horizon]["architecture"])
        axis.set_title(
            f"({PANEL_LETTERS[panel]})  {horizon}-day lead\n{architecture}",
            pad=4.0,
            linespacing=1.05,
        )
        panel_details = panel_diagnostics[PANEL_LETTERS[panel]]
        metrics = panel_details["metrics_all_finite_pairs"]
        shown = panel_details["display"]["in_bounds"]
        axis.text(
            0.035,
            0.965,
            f"RMSE = {metrics['RMSE']:.3f}\nKGE = {metrics['KGE']:.3f}\n"
            f"N = {metrics['N']:,}; shown = {shown:,}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.8,
            color=INK,
            linespacing=1.18,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": GRID,
                "linewidth": 0.55,
                "alpha": 0.94,
            },
        )
    fig.suptitle(
        f"SEED predictions versus {info['source']} in-situ {target} "
        f"({YEAR} external benchmark)",
        fontsize=9.4,
        fontweight="semibold",
        color=INK,
    )
    fig.supxlabel(f"Observed {target} ({info['unit_label']})", fontsize=8.2, color=INK)
    fig.supylabel(f"Predicted {target} ({info['unit_label']})", fontsize=8.2, color=INK)
    if handle is None:
        raise RuntimeError(f"No {target} density panel rendered")

    maximum_count = max(
        int(np.max(hexbin.get_array()))
        for hexbin in density_hexbins
        if hexbin.get_array().size
    )
    maximum_log = max(1.0, float(math.log10(maximum_count)))
    norm = mcolors.LogNorm(vmin=1.0, vmax=float(maximum_count))
    for density_hexbin in density_hexbins:
        density_hexbin.set_norm(norm)

    colorbar = fig.colorbar(
        handle,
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
    colorbar.set_label("Grid-cell-day pairs per bin (log scale)")
    colorbar.ax.tick_params(labelsize=7.0)

    outputs = []
    for extension in ("png", "pdf"):
        output = FIGURE_DIR / f"{info['figure_name']}.{extension}"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=600, facecolor="white")
        outputs.append(output)
    plt.close(fig)
    diagnostics = {
        "density_method": "matplotlib hexbin",
        "hexbin_gridsize": int(info["bins"]),
        "occupied_bin_glyph": "hexagon",
        "shared_axis_limits": [low, high],
        "shared_color_scale_log10_max": maximum_log,
        "maximum_bin_count": maximum_count,
        "panels": panel_diagnostics,
    }
    return outputs, diagnostics


def write_outputs(
    paired: dict[tuple[str, int], pd.DataFrame],
    mappings: dict[str, pd.DataFrame],
    observation_diagnostics: dict[str, Any],
    selection_manifest: dict[str, Any],
    records: list[dict[str, Any]],
    figure_paths: list[Path],
    figure_diagnostics: dict[str, Any],
) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    columns = [
        "target",
        "horizon_days",
        "model_id",
        "architecture",
        "date",
        "station_id",
        "source_station_count",
        "station_lat",
        "station_lon",
        "grid_lat",
        "grid_lon",
        "distance_km",
        "observed",
        "predicted",
        "prediction_source",
    ]
    paired_table = pd.concat(
        [paired[key][columns] for key in sorted(paired)], ignore_index=True
    ).sort_values(["target", "horizon_days", "date", "station_id"])
    paired_csv = DATA_DIR / "paired_gridcell_day_values.csv"
    paired_table.to_csv(paired_csv, index=False, quoting=csv.QUOTE_MINIMAL, float_format="%.8g")

    mapping_table = pd.concat(
        [frame.assign(target=target) for target, frame in mappings.items()], ignore_index=True
    )
    mapping_csv = DATA_DIR / "station_to_seed_grid_mapping.csv"
    mapping_table.to_csv(mapping_csv, index=False, float_format="%.8g")

    metric_rows = []
    for target, horizon in sorted(paired):
        frame = paired[(target, horizon)]
        record = next(
            record
            for record in records
            if record["target"] == target and int(record["horizon"]) == horizon
        )
        metric_rows.append(
            {
                "target": target,
                "horizon_days": horizon,
                "model_id": record["model_id"],
                "architecture": record["architecture"],
                **metrics_for(frame),
            }
        )
    metrics_csv = DATA_DIR / "insitu_metrics.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_csv, index=False, float_format="%.8g")

    provenance = {
        "schema": "seed.insitu_prediction_density_2019.v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_period": [f"{YEAR}-01-01", f"{YEAR}-12-31"],
        "evaluation_role": (
            "external observation-source evaluation; the six models were selected on 2019 ELM "
            "validation metrics, while AmeriFlux and SCAN observations were not used for selection"
        ),
        "limitations": [
            "External observational benchmark during the 2019 ELM model-selection year.",
            "Point-scale tower and probe observations are compared with 0.125-degree grid-cell predictions.",
            "Grid-cell-day pairs are serially correlated and are not statistically independent samples; no uncertainty interval is claimed.",
            "SCAN SMS.I-1 is an instantaneous daily record, whereas the SEED endpoint is daily.",
            "SCAN time-of-day is unavailable and station dates are local, so exact-date pairing cannot resolve a possible daily-boundary mismatch.",
            "Visible horizontal prediction bands are raw model output; no smoothing or interpolation is applied.",
        ],
        "prediction_semantics": "one endpoint grid map at lead day K, paired by target date",
        "spatial_pairing": {
            "method": (
                "nearest SEED grid-cell center by great-circle distance, followed by a mean of "
                "co-located observations within each grid-cell/date"
            ),
            "weighting_unit": (
                "one paired value per SEED grid-cell/date; co-located towers are not double-weighted"
            ),
            "maximum_allowed_distance_km": 20.0,
            "maximum_actual_distance_km": float(mapping_table.distance_km.max()),
            "mean_actual_distance_km": float(mapping_table.distance_km.mean()),
            "mapping_csv": str(mapping_csv),
        },
        "observations": observation_diagnostics,
        "inputs": {
            "AmeriFlux_ET.zip": {
                "path": str(AMERIFLUX_ARCHIVE),
                "bytes": AMERIFLUX_ARCHIVE.stat().st_size,
                "sha256": sha256(AMERIFLUX_ARCHIVE),
            },
            "SCAN_SM.zip": {
                "path": str(SCAN_ARCHIVE),
                "bytes": SCAN_ARCHIVE.stat().st_size,
                "sha256": sha256(SCAN_ARCHIVE),
            },
            "selection_manifest": {
                "path": str(SELECTION_MANIFEST),
                "schema": selection_manifest.get("schema"),
                "status": selection_manifest.get("status"),
                "sha256": sha256(SELECTION_MANIFEST),
            },
            "generator": {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256(Path(__file__).resolve()),
            },
        },
        "models": [
            {
                "target": record["target"],
                "horizon_days": int(record["horizon"]),
                "model_id": record["model_id"],
                "architecture": record["architecture"],
                "prediction_path": record["corrected_2019_prediction"]["path"],
                "prediction_sha256": record["corrected_2019_prediction"]["sha256"],
            }
            for record in records
        ],
        "figure_method": {
            "template": str(
                REPO / "figures" / "scripts" / "generate_figures_09_13.py"
            ),
            "density": "Matplotlib hexbin density matching the legacy non-spatial prediction-versus-observation figures; empty bins rendered white; shared target-specific logarithmic count scale",
            "color": "viridis",
            "reference_line": "dashed 1:1 line; not a fitted regression",
            "metrics": "RMSE and KGE computed from all finite grid-cell-day pairs, including pairs outside display limits",
            "panels": figure_diagnostics,
        },
        "outputs": {
            "figures": [
                {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in figure_paths
            ],
            "paired_values": {
                "path": str(paired_csv),
                "rows": int(len(paired_table)),
                "sha256": sha256(paired_csv),
            },
            "metrics": {"path": str(metrics_csv), "sha256": sha256(metrics_csv)},
            "station_mapping": {"path": str(mapping_csv), "sha256": sha256(mapping_csv)},
        },
    }
    manifest_path = OUT_ROOT / "insitu_validation_manifest.json"
    manifest_path.write_text(json.dumps(provenance, indent=2) + "\n")


def main() -> None:
    global ROOT, OUT_ROOT, FIGURE_DIR, DATA_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    ROOT, OUT_ROOT = args.input_root.resolve(), args.output.resolve()
    FIGURE_DIR, DATA_DIR = OUT_ROOT / "figures", OUT_ROOT / "data"
    global AMERIFLUX_ARCHIVE, SCAN_ARCHIVE
    AMERIFLUX_ARCHIVE = ROOT / "AmeriFlux_ET.zip"
    SCAN_ARCHIVE = ROOT / "SCAN_SM.zip"
    et_observations, et_diagnostics = load_ameriflux_et()
    sm_observations, sm_diagnostics = load_scan_sm()
    selection_manifest, records = load_selected_records()
    paired, mappings = pair_predictions(
        {"ET": et_observations, "SM": sm_observations}, records
    )
    figure_paths: list[Path] = []
    figure_diagnostics: dict[str, Any] = {}
    for target in ("ET", "SM"):
        outputs, diagnostics = make_density_figure(target, paired, records)
        figure_paths.extend(outputs)
        figure_diagnostics[target] = diagnostics
    write_outputs(
        paired,
        mappings,
        {"ET": et_diagnostics, "SM": sm_diagnostics},
        selection_manifest,
        records,
        figure_paths,
        figure_diagnostics,
    )
    print("Generated:")
    for path in figure_paths:
        print(path)
    print(OUT_ROOT / "insitu_validation_manifest.json")


if __name__ == "__main__":
    main()
