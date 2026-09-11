#!/usr/bin/env python3
"""Validate and inventory ELM finidat files used by the runtime benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

EXPECTED_DIMS = {
    "gridcell": 12741,
    "topounit": 12741,
    "landunit": 50928,
    "column": 203676,
    "pft": 407532,
    "levgrnd": 15,
}
HIERARCHY_VARIABLES = (
    "grid1d_lon",
    "grid1d_lat",
    "grid1d_ixy",
    "grid1d_jxy",
    "land1d_ixy",
    "land1d_jxy",
    "land1d_ityplun",
    "land1d_wtxy",
    "pfts1d_ixy",
    "pfts1d_jxy",
    "pfts1d_itypveg",
    "pfts1d_wtxy",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def scalar(ds: Dataset, name: str) -> int:
    return int(np.asarray(ds.variables[name][:]).reshape(-1)[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--restart-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "2019-01-01": args.reference.resolve(),
        "2019-04-01": (args.restart_dir / "elm_benchmark_restart_prep_2019.elm.r.2019-04-01-00000.nc").resolve(),
        "2019-07-01": (args.restart_dir / "elm_benchmark_restart_prep_2019.elm.r.2019-07-01-00000.nc").resolve(),
        "2019-10-01": (args.restart_dir / "elm_benchmark_restart_prep_2019.elm.r.2019-10-01-00000.nc").resolve(),
    }
    for path in paths.values():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    with Dataset(args.reference) as reference:
        reference_hierarchy = {
            name: np.asarray(reference.variables[name][:]) for name in HIERARCHY_VARIABLES
        }

    entries = []
    for initialization_date, path in paths.items():
        with Dataset(path) as ds:
            dimensions = {name: len(ds.dimensions[name]) for name in EXPECTED_DIMS}
            if dimensions != EXPECTED_DIMS:
                raise ValueError(f"wrong restart dimensions in {path}: {dimensions}")
            for name, expected in reference_hierarchy.items():
                actual = np.asarray(ds.variables[name][:])
                if not np.array_equal(actual, expected):
                    raise ValueError(f"hierarchy mismatch for {name} in {path}")

            current_ymd = scalar(ds, "timemgr_rst_curr_ymd")
            current_tod = scalar(ds, "timemgr_rst_curr_tod")
            expected_ymd = int(initialization_date.replace("-", ""))
            mode = "exact_trajectory_restart"
            if initialization_date == "2019-01-01":
                if current_ymd != 21600101 or current_tod != 0:
                    raise ValueError("supplied equilibrated spin-up restart date changed unexpectedly")
                mode = "equilibrated_spinup_finidat_date_remap"
            elif current_ymd != expected_ymd or current_tod != 0:
                raise ValueError(
                    f"restart time mismatch in {path}: {current_ymd}/{current_tod} != {expected_ymd}/0"
                )

            entries.append(
                {
                    "initialization_date": initialization_date,
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "restart_current_ymd": current_ymd,
                    "restart_current_tod": current_tod,
                    "initialization_mode": mode,
                    "dimensions": dimensions,
                    "hierarchy_matches_reference": True,
                }
            )

    report = {
        "status": "pass",
        "validated_at": datetime.now().astimezone().isoformat(),
        "reference_restart": str(args.reference.resolve()),
        "restarts": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "pass", "restarts": len(entries)}))


if __name__ == "__main__":
    main()
