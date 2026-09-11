#!/usr/bin/env python3
"""Check runtime summaries against the saved repetitions."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("timings must be positive and finite")
    q25, median, q75, p95 = np.percentile(values, [25, 50, 75, 95])
    return np.array([median, q75 - q25, p95])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--data", type=Path, default=root / "figures/data/runtime")
    parser.add_argument("--output", type=Path, default=root / "outputs/runtime_verification.json")
    args = parser.parse_args()
    elm = read_csv(args.data / "elm_runtime_benchmark_timings.csv")
    seed = read_csv(args.data / "ml_inference_pair_timings.csv")
    expected = read_csv(args.data / "elm_ml_runtime_comparison_summary.csv")
    rows = []
    for row in expected:
        lead = int(row["horizon_days"])
        elm_values = [float(r["total_wall_seconds"]) for r in elm if int(r["horizon_days"]) == lead and int(r["nodes"]) == 1]
        seed_values = [float(r["pair_seconds"]) for r in seed if int(r["horizon_days"]) == lead]
        assert len(elm_values) == 12 and len(seed_values) == 200
        for prefix, values in (("elm_one_node", elm_values), ("ml_pair", seed_values)):
            reported = [float(row[f"{prefix}_{key}_seconds"]) for key in ("median", "iqr", "p95")]
            np.testing.assert_allclose(summary(values), reported, rtol=1e-12, atol=1e-12)
        ratio = np.median(elm_values) / np.median(seed_values)
        np.testing.assert_allclose(ratio, float(row["one_node_elm_to_one_a40_speedup"]), rtol=1e-12)
        rows.append({"lead_days": lead, "elm_to_seed_ratio": float(ratio), "status": "pass"})
    scaling = json.loads((args.data / "elm_runtime_scaling.json").read_text())
    baseline = float(scaling[0]["median_seconds"])
    for row in scaling:
        values = [float(r["total_wall_seconds"]) for r in elm if r["initialization_date"] == "2019-07-01" and int(r["horizon_days"]) == 90 and int(r["nodes"]) == row["nodes"]]
        assert len(values) == 3
        np.testing.assert_allclose(np.median(values), row["median_seconds"], rtol=1e-12)
        np.testing.assert_allclose(baseline / (row["nodes"] * np.median(values)), row["parallel_efficiency"], rtol=1e-12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print("runtime medians, IQRs, p95s, ratios, and scaling match")


if __name__ == "__main__":
    main()
