#!/usr/bin/env python3
"""Aggregate ELM repetitions into timing and scaling summaries."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

REQUESTED_COLUMNS = [
    "initialization_date",
    "horizon_days",
    "repetition",
    "nodes",
    "physical_cores_per_node",
    "mpi_ranks",
    "openmp_threads",
    "initialization_seconds",
    "model_advance_seconds",
    "output_io_seconds",
    "total_wall_seconds",
    "output_file_bytes",
    "exit_status",
]


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def percentile(values: list[float], quantile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), quantile))


def recover_cime_timing(root: Path, record_path: Path, record: dict[str, object]) -> None:
    """Backfill CIME timers if an early harness revision lost only the path."""
    if record.get("initialization_seconds") is not None and record.get("model_advance_seconds") is not None:
        return
    config_id = record_path.parent.name
    case_root = root / "cases" / f"elm_bench_{config_id}"
    candidates = sorted((case_root / "timing").glob(f"e3sm_timing.*.{record['lid']}"))
    if not candidates:
        return
    text = candidates[-1].read_text(errors="replace")
    init_match = re.search(r"Init Time\s*:\s*([0-9.]+) seconds", text)
    run_match = re.search(r"Run Time\s*:\s*([0-9.]+) seconds", text)
    final_match = re.search(r"Final Time\s*:\s*([0-9.]+) seconds", text)
    if not init_match or not run_match:
        return
    record["initialization_seconds"] = float(init_match.group(1))
    record["model_advance_seconds"] = float(run_match.group(1))
    if final_match:
        old_final = float(record.get("elm_finalization_seconds") or 0.0)
        new_final = float(final_match.group(1))
        record["elm_finalization_seconds"] = new_final
        record["output_io_seconds"] = float(record["output_io_seconds"]) - old_final + new_final
    record["timing_file"] = str(candidates[-1].resolve())
    record["timing_recovered_during_aggregation"] = True
    record_path.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.benchmark_root.resolve()
    run_root = root / "results" / "runs"
    output_root = root / "results"
    output_root.mkdir(parents=True, exist_ok=True)

    records = []
    for path in sorted(run_root.glob("*/run_rep*.json")):
        record = json.loads(path.read_text())
        recover_cime_timing(root, path, record)
        record["record_path"] = str(path.resolve())
        records.append(record)
    if len(records) != 42:
        raise ValueError(f"expected 42 timed repetition records, found {len(records)}")
    if any(int(record["exit_status"]) != 0 for record in records):
        raise ValueError("one or more timed repetitions failed")
    if any(not record.get("endpoint_validation") for record in records):
        raise ValueError("one or more endpoint validations are missing")

    timing_csv = output_root / "elm_runtime_benchmark_timings.csv"
    with timing_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REQUESTED_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow({column: record.get(column) for column in REQUESTED_COLUMNS})

    groups: dict[tuple[str, int, int], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        key = (record["initialization_date"], int(record["horizon_days"]), int(record["nodes"]))
        groups[key].append(record)

    summaries = []
    for key, group in sorted(groups.items()):
        wall = [float(record["total_wall_seconds"]) for record in group]
        init = [float(record["initialization_seconds"]) for record in group]
        advance = [float(record["model_advance_seconds"]) for record in group]
        output = [float(record["output_io_seconds"]) for record in group]
        nodes = key[2]
        cores = nodes * 20
        summaries.append(
            {
                "initialization_date": key[0],
                "horizon_days": key[1],
                "nodes": nodes,
                "repetitions": len(group),
                "median_total_wall_seconds": statistics.median(wall),
                "iqr_total_wall_seconds": percentile(wall, 75) - percentile(wall, 25),
                "p95_total_wall_seconds": percentile(wall, 95),
                "median_initialization_seconds": statistics.median(init),
                "median_model_advance_seconds": statistics.median(advance),
                "median_output_io_seconds": statistics.median(output),
                "median_cpu_core_hours": statistics.median(wall) * cores / 3600.0,
                "median_cpu_node_hours": statistics.median(wall) * nodes / 3600.0,
            }
        )

    summary_csv = output_root / "elm_runtime_benchmark_summary.csv"
    with summary_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    july = {
        int(summary["nodes"]): summary
        for summary in summaries
        if summary["initialization_date"] == "2019-07-01" and int(summary["horizon_days"]) == 90
    }
    if sorted(july) != [1, 2, 4]:
        raise ValueError("July 1 seasonal scaling results are incomplete")
    t1 = float(july[1]["median_total_wall_seconds"])
    scaling = []
    for nodes in (1, 2, 4):
        elapsed = float(july[nodes]["median_total_wall_seconds"])
        scaling.append(
            {
                "nodes": nodes,
                "mpi_ranks": nodes * 20,
                "median_seconds": elapsed,
                "speedup_vs_1_node": t1 / elapsed,
                "parallel_efficiency": t1 / (nodes * elapsed),
            }
        )
    scaling_path = output_root / "elm_runtime_scaling.json"
    scaling_path.write_text(json.dumps(scaling, indent=2) + "\n")

    print(timing_csv)
    print(summary_csv)
    print(scaling_path)


if __name__ == "__main__":
    main()
