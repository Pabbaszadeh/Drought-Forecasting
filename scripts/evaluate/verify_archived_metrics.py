#!/usr/bin/env python3
"""Check published metrics against full archived endpoint arrays."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from seed.evaluation.metrics import daily_spatial_metrics, kge, rmse, temporal_gridcell_metrics


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=root / "outputs/metric_verification.json")
    args = parser.parse_args()
    with (root / "figures/data/canonical_2020_metrics.csv").open() as handle:
        expected = {(row["target"], int(row["horizon_days"]), row["benchmark"]): row for row in csv.DictReader(handle)}
    records = []
    for target in ("ET", "SM"):
        for lead in (7, 30, 90):
            path = args.input_root / f"independent_holdout_2020/metrics/analysis_arrays/{target.lower()}_{lead}d_analysis.npz"
            with np.load(path, allow_pickle=False) as archive:
                observed, predicted = archive["observed"], archive["predicted"]
                temporal = temporal_gridcell_metrics(observed, predicted)
                spatial = daily_spatial_metrics(observed, predicted)
                with np.load(root / f"figures/data/{target.lower()}_{lead}d_analysis.npz") as compact:
                    for name, value in (("gridcell_model_rmse", temporal["rmse"]), ("gridcell_model_kge", temporal["kge"]),
                                        ("spatial_model_rmse", spatial["rmse"]), ("spatial_model_kge", spatial["kge"])):
                        np.testing.assert_allclose(value, compact[name], rtol=2e-6, atol=2e-6, equal_nan=True)
                dates = archive["dates"].astype("datetime64[D]")
                period = (dates >= np.datetime64("2020-08-13")) & (dates <= np.datetime64("2020-12-31"))
                assert period.sum() == 141
                obs, pred, persistence = observed[period], predicted[period], archive["persistence"][period]
                paired = np.isfinite(obs) & np.isfinite(pred) & np.isfinite(persistence)
                obs, pred, persistence = [np.where(paired, value, np.nan) for value in (obs, pred, persistence)]
                model = temporal_gridcell_metrics(obs, pred, minimum_count=141)
                baseline = temporal_gridcell_metrics(obs, persistence, minimum_count=141)
                with np.load(root / f"figures/data/{target.lower()}_{lead}d_analysis.npz") as compact:
                    np.testing.assert_array_equal(model["count"], compact["sensitivity_valid_count"])
                    np.testing.assert_allclose(baseline["rmse"] - model["rmse"], compact["sensitivity_rmse_gain"], rtol=2e-6, atol=2e-6, equal_nan=True)
                    np.testing.assert_allclose(model["kge"] - baseline["kge"], compact["sensitivity_kge_gain"], rtol=2e-6, atol=2e-6, equal_nan=True)
                support = archive["benchmark_common_support"].astype(bool)
                reference = np.where(support, observed, np.nan)
                for benchmark, key in (("selected_model", "predicted"), ("persistence", "persistence"),
                                       ("training_climatology", "training_climatology")):
                    comparison = np.where(support, archive[key], np.nan)
                    score, count = rmse(reference, comparison)
                    efficiency = kge(reference, comparison)[0]
                    row = expected[target, lead, benchmark]
                    np.testing.assert_allclose([score, efficiency], [float(row["RMSE"]), float(row["KGE"])], rtol=2e-6, atol=2e-6)
                    assert int(count) == int(row["n_valid"])
                records.append({"target": target, "lead_days": lead, "pooled_and_spatial_metrics": "pass"})
                print(target, lead, "pass", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
