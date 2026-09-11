"""Compare modeled categories with USDM on common land cells."""

import json
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import shape
from sklearn.metrics import cohen_kappa_score


def area_weighted_exact(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weights * (a == b)) / np.sum(weights))


def comparison_metrics(
    reference: np.ndarray,
    comparison: np.ndarray,
    valid: np.ndarray,
    latitude: np.ndarray,
) -> dict[str, float | int]:
    mask = valid & np.isfinite(reference) & np.isfinite(comparison)
    a = np.asarray(reference[mask], dtype=np.int8)
    b = np.asarray(comparison[mask], dtype=np.int8)
    weights = np.cos(np.deg2rad(latitude[mask].astype(np.float64)))
    if a.size == 0 or np.sum(weights) <= 0:
        raise ValueError("No common support for categorical comparison")
    drought_union = (a > 0) | (b > 0)
    drought_union_weights = weights[drought_union]
    drought_union_exact = (
        float(
            np.sum(drought_union_weights * (a[drought_union] == b[drought_union]))
            / np.sum(drought_union_weights)
        )
        if np.sum(drought_union_weights) > 0
        else float("nan")
    )
    return {
        "n_grid_cells": int(a.size),
        "area_weighted_exact_agreement_percent": 100.0 * area_weighted_exact(a, b, weights),
        "area_weighted_drought_union_exact_agreement_percent": 100.0
        * drought_union_exact,
        "area_weighted_within_one_category_percent": 100.0
        * float(np.sum(weights * (np.abs(a - b) <= 1)) / np.sum(weights)),
        "area_weighted_mean_absolute_category_difference": float(
            np.sum(weights * np.abs(a - b)) / np.sum(weights)
        ),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(
                a,
                b,
                labels=np.arange(6),
                weights="quadratic",
                sample_weight=weights,
            )
        ),
    }


def _iter_polygons(geom):
    if geom.geom_type == "Polygon":
        yield geom
    elif geom.geom_type == "MultiPolygon":
        yield from geom.geoms
    elif geom.geom_type == "GeometryCollection":
        for item in geom.geoms:
            yield from _iter_polygons(item)

def _rasterize_usdm_to_grid(geojson_path: Path, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    with geojson_path.open("r", encoding="utf-8") as f:
        feature_collection = json.load(f)

    lon2d, lat2d = np.meshgrid(lon, lat)
    out = np.zeros(lat2d.shape, dtype=np.int8)
    bbox = (float(np.nanmin(lon)), float(np.nanmin(lat)), float(np.nanmax(lon)), float(np.nanmax(lat)))

    features = []
    for feature in feature_collection["features"]:
        dm_value = int(feature["properties"]["DM"]) + 1
        for geom in _iter_polygons(shape(feature["geometry"])):
            gx0, gy0, gx1, gy1 = geom.bounds
            if gx1 < bbox[0] or gx0 > bbox[2] or gy1 < bbox[1] or gy0 > bbox[3]:
                continue
            features.append((dm_value, geom, geom.bounds))

    for dm_value, geom, bounds in features:
        bbox_mask = (
            (lon2d >= bounds[0])
            & (lon2d <= bounds[2])
            & (lat2d >= bounds[1])
            & (lat2d <= bounds[3])
            & (out == 0)
        )
        if not np.any(bbox_mask):
            continue
        inside = contains_xy(geom, lon2d[bbox_mask], lat2d[bbox_mask])
        rows, cols = np.where(bbox_mask)
        out[rows[inside], cols[inside]] = dm_value
    return out
