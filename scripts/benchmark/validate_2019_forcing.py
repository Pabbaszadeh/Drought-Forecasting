#!/usr/bin/env python3
"""Validate the staged monthly 2019 NLDAS forcing used by ELM."""

from __future__ import annotations

import argparse
import calendar
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from netCDF4 import Dataset, num2date

REQUIRED = {
    "PSRF",
    "TBOT",
    "WIND",
    "QBOT",
    "FLDS",
    "FSDS",
    "PRECTmms",
    "LATIXY",
    "LONGXY",
    "time",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("forcing_dir", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    report: dict[str, object] = {
        "year": 2019,
        "forcing_dir": str(args.forcing_dir.resolve()),
        "source_dir": str(args.source_dir.resolve()) if args.source_dir else None,
        "files": [],
    }
    all_dates = []

    for month in range(1, 13):
        path = args.forcing_dir / f"clmforc.nldas.2019-{month:02d}.nc"
        expected_count = calendar.monthrange(2019, month)[1] * 24
        if not path.is_file():
            raise FileNotFoundError(path)

        source_size = None
        if args.source_dir:
            source = args.source_dir / path.name
            if not source.is_file():
                raise FileNotFoundError(source)
            source_size = source.stat().st_size
            if source_size != path.stat().st_size:
                raise ValueError(f"staged/source size mismatch for {path.name}")

        with Dataset(path) as ds:
            if len(ds.dimensions["lat"]) != 224 or len(ds.dimensions["lon"]) != 464:
                raise ValueError(f"wrong grid in {path}")
            if len(ds.dimensions["time"]) != expected_count:
                raise ValueError(f"wrong time count in {path}")
            missing = sorted(REQUIRED.difference(ds.variables))
            if missing:
                raise ValueError(f"missing variables in {path}: {missing}")

            time_var = ds.variables["time"]
            calendar_name = str(getattr(time_var, "calendar", "")).lower()
            if calendar_name not in {"noleap", "365_day"}:
                raise ValueError(f"wrong calendar in {path}: {calendar_name}")
            values = np.asarray(time_var[:], dtype=np.float64)
            decoded = num2date(
                values,
                units=time_var.units,
                calendar=calendar_name,
                only_use_cftime_datetimes=True,
            )
            all_dates.extend(decoded.tolist())
            report["files"].append(
                {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "source_bytes": source_size,
                    "records": expected_count,
                    "calendar": calendar_name,
                    "time_units": time_var.units,
                    "first_time": str(decoded[0]),
                    "last_time": str(decoded[-1]),
                }
            )

    if len(all_dates) != 8760:
        raise ValueError(f"expected 8760 records, got {len(all_dates)}")
    for index, (left, right) in enumerate(zip(all_dates, all_dates[1:], strict=False)):
        step_seconds = (right - left).total_seconds()
        # The source stores time as float32 days, so decoded timestamps can
        # differ from an exact hour by roughly one second late in a month.
        if not np.isclose(step_seconds, 3600.0, rtol=0.0, atol=2.0):
            raise ValueError(f"non-hourly step at global index {index}: {left} -> {right}")
    first = all_dates[0]
    last = all_dates[-1]
    if (first.year, first.month, first.day, first.hour) != (2019, 1, 1, 0) or (
        last.year,
        last.month,
        last.day,
        last.hour,
    ) != (2019, 12, 31, 23):
        raise ValueError("forcing endpoints do not cover all of 2019")

    report.update(
        {
            "status": "pass",
            "total_records": len(all_dates),
            "first_time": str(all_dates[0]),
            "last_time": str(all_dates[-1]),
            "validated_at": datetime.now().astimezone().isoformat(),
        }
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "pass", "records": 8760, "files": 12}))


if __name__ == "__main__":
    main()
