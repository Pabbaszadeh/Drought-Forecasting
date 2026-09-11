#!/usr/bin/env python3
"""Run an ELM benchmark configuration sequentially inside one Slurm allocation."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from extract_endpoint import extract_endpoint

TIMING_PATTERNS = {
    "initialization_seconds": re.compile(r"Init Time\s*:\s*([0-9.]+) seconds"),
    "model_advance_seconds": re.compile(r"Run Time\s*:\s*([0-9.]+) seconds"),
    "finalization_seconds": re.compile(r"Final Time\s*:\s*([0-9.]+) seconds"),
}


def command_text(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # metadata collection must not abort a scientific run
        return f"unavailable: {exc}"


def parse_timing(path: Path | None) -> dict[str, float | None]:
    parsed: dict[str, float | None] = {key: None for key in TIMING_PATTERNS}
    if path is None or not path.is_file():
        return parsed
    text = path.read_text(errors="replace")
    for key, pattern in TIMING_PATTERNS.items():
        match = pattern.search(text)
        if match:
            parsed[key] = float(match.group(1))
    return parsed


def generate_cime_timing(caseroot: Path, lid: str) -> Path | None:
    cime_root = Path(os.environ["E3SM_ROOT"]) / "cime"
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(cime_root)!r})\n"
        "from CIME.case import Case\n"
        "from CIME.get_timing import get_timing\n"
        f"with Case({str(caseroot)!r}, read_only=True) as case:\n"
        f"    get_timing(case, {lid!r})\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)
    candidates = sorted((caseroot / "timing").glob(f"e3sm_timing.*.{lid}"))
    return candidates[-1] if candidates else None


def archive_model_artifacts(rundir: Path, archive: Path, case_name: str, lid: str) -> None:
    archive.mkdir(parents=True, exist_ok=True)
    patterns = [
        f"{case_name}.elm.h*.nc",
        f"{case_name}.*.r.*.nc",
        f"{case_name}.cpl.hi.*.nc",
        f"*.log.{lid}",
        "atm.log.*",
        "lnd.log.*",
        "cpl.log.*",
        "rof.log.*",
        "memory.*.log.*",
        "io_perf_summary*",
        "rpointer.*",
    ]
    seen: set[Path] = set()
    for pattern in patterns:
        for path in rundir.glob(pattern):
            if path in seen or not path.exists():
                continue
            seen.add(path)
            shutil.move(str(path), archive / path.name)
    timing = rundir / "timing"
    if timing.exists():
        shutil.move(str(timing), archive / "timing")


def write_environment_metadata(path: Path, args: argparse.Namespace, executable: Path) -> None:
    metadata = {
        "captured_at": datetime.now().astimezone().isoformat(),
        "hostname": command_text(["hostname"]),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE"),
        "requested_nodes": args.nodes,
        "requested_mpi_ranks": args.mpi_ranks,
        "openmp_threads": args.openmp_threads,
        "lscpu_json": command_text(["lscpu", "--json"]),
        "memory_kib": {
            line.split(":", 1)[0]: line.split(":", 1)[1].strip()
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemTotal:", "MemAvailable:"))
        },
        "compiler": command_text(["gfortran", "--version"]),
        "mpi": command_text(["ompi_info", "--version"]),
        "loaded_modules": os.environ.get("LOADEDMODULES", ""),
        "executable": str(executable.resolve()),
        "executable_bytes": executable.stat().st_size,
        "e3sm_commit": command_text(
            ["git", "-C", os.environ["E3SM_ROOT"], "rev-parse", "HEAD"]
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caseroot", type=Path, required=True)
    parser.add_argument("--initialization-date", required=True)
    parser.add_argument("--horizon-days", type=int, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--mpi-ranks", type=int, required=True)
    parser.add_argument("--openmp-threads", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    args = parser.parse_args()

    args.caseroot = args.caseroot.resolve()
    case_name = args.caseroot.name
    query = args.caseroot / "xmlquery"
    rundir = Path(subprocess.check_output([query, "RUNDIR", "--value"], cwd=args.caseroot, text=True).strip())
    executable = Path(subprocess.check_output([query, "EXEROOT", "--value"], cwd=args.caseroot, text=True).strip()) / "e3sm.exe"
    if not executable.is_file():
        raise FileNotFoundError(executable)
    rundir.mkdir(parents=True, exist_ok=True)

    config_id = f"{args.initialization_date.replace('-', '')}_{args.horizon_days:03d}d_{args.nodes}n"
    config_results = args.result_root.resolve() / config_id
    config_raw = args.raw_root.resolve() / config_id
    config_results.mkdir(parents=True, exist_ok=True)
    config_raw.mkdir(parents=True, exist_ok=True)
    write_environment_metadata(config_results / "environment.json", args, executable)

    entries: list[tuple[str, int | None]] = [("warmup", None)] * args.warmups + [
        ("timed", repetition) for repetition in range(1, args.repetitions + 1)
    ]
    for _sequence, (kind, repetition) in enumerate(entries, start=1):
        label = "warmup" if kind == "warmup" else f"rep{repetition}"
        lid = f"{os.environ.get('SLURM_JOB_ID', 'local')}.{config_id}.{label}"
        timing_dir = rundir / "timing"
        if timing_dir.exists():
            shutil.move(str(timing_dir), config_raw / f"orphan_timing_before_{label}")
        (timing_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["LID"] = lid
        env["OMP_NUM_THREADS"] = str(args.openmp_threads)
        model_log = rundir / f"e3sm.log.{lid}"
        command = [
            "srun",
            "--exclusive",
            "--mpi=pmix",
            "--nodes",
            str(args.nodes),
            "--ntasks",
            str(args.mpi_ranks),
            "--cpus-per-task",
            str(args.openmp_threads),
            "--cpu-bind=cores",
            str(executable),
        ]

        started_at = datetime.now().astimezone().isoformat()
        total_start = time.monotonic()
        with model_log.open("w") as stream:
            completed = subprocess.run(command, cwd=rundir, env=env, stdout=stream, stderr=subprocess.STDOUT)
        model_end = time.monotonic()

        endpoint_result: dict[str, object] | None = None
        endpoint_error: str | None = None
        endpoint_path = config_results / f"endpoint_{label}.nc"
        validation_path = config_results / f"endpoint_{label}.validation.json"
        io_start = time.monotonic()
        if completed.returncode == 0:
            try:
                histories = sorted(rundir.glob(f"{case_name}.elm.h0.*.nc"))
                endpoint_result = extract_endpoint(
                    histories,
                    endpoint_path,
                    validation_path,
                    args.initialization_date,
                    args.horizon_days,
                )
            except Exception as exc:
                endpoint_error = f"{type(exc).__name__}: {exc}"
        io_end = time.monotonic()
        total_end = io_end

        timing_path: Path | None = None
        timing_error: str | None = None
        if completed.returncode == 0:
            try:
                timing_path = generate_cime_timing(args.caseroot, lid)
            except Exception as exc:
                timing_error = f"{type(exc).__name__}: {exc}"
        timing = parse_timing(timing_path)
        finalization = timing.pop("finalization_seconds")
        endpoint_seconds = io_end - io_start
        output_io_seconds = endpoint_seconds + (finalization or 0.0)
        success = completed.returncode == 0 and endpoint_result is not None

        record = {
            "kind": kind,
            "initialization_date": args.initialization_date,
            "horizon_days": args.horizon_days,
            "repetition": repetition,
            "nodes": args.nodes,
            "physical_cores_per_node": 20,
            "mpi_ranks": args.mpi_ranks,
            "openmp_threads": args.openmp_threads,
            "initialization_seconds": timing["initialization_seconds"],
            "model_advance_seconds": timing["model_advance_seconds"],
            "output_io_seconds": output_io_seconds,
            "elm_finalization_seconds": finalization,
            "endpoint_postprocess_seconds": endpoint_seconds,
            "srun_wall_seconds": model_end - total_start,
            "total_wall_seconds": total_end - total_start,
            "output_file_bytes": endpoint_result["output_file_bytes"] if endpoint_result else 0,
            "elm_history_file_bytes": sum(
                path.stat().st_size for path in rundir.glob(f"{case_name}.elm.h0.*.nc")
            ),
            "exit_status": 0 if success else (completed.returncode or 1),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_job_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
            "lid": lid,
            "started_at": started_at,
            "finished_at": datetime.now().astimezone().isoformat(),
            "command": command,
            "endpoint_validation": endpoint_result,
            "endpoint_error": endpoint_error,
            "timing_file": str(timing_path.resolve()) if timing_path else None,
            "timing_error": timing_error,
        }
        record_path = config_results / f"run_{label}.json"
        record_path.write_text(json.dumps(record, indent=2) + "\n")

        archive_model_artifacts(rundir, config_raw / label, case_name, lid)
        if not success:
            raise RuntimeError(f"{config_id} {label} failed; see {record_path}")


if __name__ == "__main__":
    main()
