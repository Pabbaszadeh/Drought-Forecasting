#!/usr/bin/env python3
"""Recompute USDM agreement from the published two-case fields."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from seed.evaluation.categories import _rasterize_usdm_to_grid, comparison_metrics


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "figures/data/usdm_2020.npz")
    parser.add_argument("--usdm-dir", type=Path, help="optionally verify official usdm_YYYYMMDD.json polygons")
    parser.add_argument("--output", type=Path, default=root / "outputs/usdm_agreement.csv")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    rows = []
    for index, date in enumerate(data["dates"].astype("datetime64[D]")):
        if args.usdm_dir:
            path = args.usdm_dir / f"usdm_{str(date).replace('-', '')}.json"
            categories = _rasterize_usdm_to_grid(path, data["lat"][:, 0], data["lon"][0])
            np.testing.assert_array_equal(categories, data["usdm_category"][index])
        for label, reference, comparison in (
            ("ELM vs USDM", "usdm_category", "elm_category"),
            ("SEED vs USDM", "usdm_category", "emulator_category"),
            ("ELM vs SEED", "elm_category", "emulator_category"),
        ):
            metrics = comparison_metrics(data[reference][index], data[comparison][index],
                                         data["common_mask"][index], data["lat"])
            rows.append({"date": str(date), "pairing": label, **metrics})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
