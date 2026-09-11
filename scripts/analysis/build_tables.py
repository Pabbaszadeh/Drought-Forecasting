#!/usr/bin/env python3
"""Build manuscript tables from configs and saved analysis results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "figures/tables")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configs = [json.loads(p.read_text()) for p in sorted((root / "configs/models").glob("*/*.json"))]
    configs.sort(key=lambda c: (c["target"], c["lead_days"]))
    write_table(args.output / "table01_prediction_contracts.csv", [
        {"input_days": c["input_days"], "lead_days": c["lead_days"], "output": "one ET or SM map"}
        for c in configs if c["target"] == "ET"])
    write_table(args.output / "table02_selected_models.csv", [
        {key: c[key] for key in ("target", "lead_days", "input_days", "architecture", "model_id")}
        for c in configs])
    runtime = json.loads((root / "configs/evaluation/runtime.json").read_text())
    write_table(args.output / "table03_runtime_allocations.csv", [
        {"system": "ELM", "allocation": f"1 CPU node; {runtime['elm']['mpi_ranks_per_node']} MPI ranks",
         "timed_repetitions": 4 * runtime["elm"]["timed_repetitions"],
         "warmup": "one per initialization and lead", "boundary": runtime["elm"]["timing_stop"]},
        {"system": "SEED", "allocation": "1 A40; 8 CPU cores; batch 1",
         "timed_repetitions": runtime["seed"]["timed_repetitions"],
         "warmup": f"{runtime['seed']['warmup_calls']} calls per model", "boundary": runtime["seed"]["timing_stop"]}])
    data = root / "figures/data"
    write_table(args.output / "table04_pooled_metrics.csv", read_csv(data / "canonical_2020_metrics.csv"))
    damping = [row for row in read_csv(data / "damping/damping_summary.csv")
               if row["variable"] in ("ET", "SM", "joint_score") and row["metric"] in ("R_SD", "R_grad")]
    write_table(args.output / "table05_spatial_damping.csv", damping)
    write_table(args.output / "table06_runtime.csv", read_csv(data / "runtime/elm_ml_runtime_comparison_summary.csv"))
    print("wrote six tables; retained source precision")


if __name__ == "__main__":
    main()
