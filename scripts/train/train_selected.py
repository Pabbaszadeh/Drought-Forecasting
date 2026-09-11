#!/usr/bin/env python3
"""Build or fit a selected configuration using the historical trainer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ARCHITECTURES = {
    "sequence_to_map": "seq2seq",
    "encoder_decoder": "encdec",
    "autoregressive": "autoregressive",
}


def training_command(config, args):
    """Keep fitting outputs separate from frozen checkpoints."""
    command = [sys.executable, "-m", "seed.training.historical"]
    options = {
        "arch": ARCHITECTURES[config["architecture"]],
        "forcing_dir": args.forcing_dir,
        "et": args.et,
        "sm": args.sm,
        "out_dir": args.output,
        "targets": config["target"],
        "seq_len": config["input_days"],
        "horizon": config["lead_days"],
        "epochs": config["maximum_epochs"],
        "batch_size": config["batch_size"],
        "years": "2015,2016,2017,2018,2019",
        "split_date": "2019-01-01",
        "hidden_channels": ",".join(map(str, config["hidden_channels"])),
        "num_convlstm_layers": len(config["hidden_channels"]),
    }
    for key in ("learning_rate", "weight_decay", "gradient_clip_norm", "early_stopping_patience",
                "scheduler", "reduce_lr_patience", "reduce_lr_factor", "min_lr", "random_seed",
                "mixed_precision", "use_sm_feature"):
        options[key] = config[key]
    for key, value in options.items():
        if value is not None:
            command.extend([f"--{key}", str(value)])
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--height", type=int, default=142)
    parser.add_argument("--width", type=int, default=95)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--forcing-dir", type=Path)
    parser.add_argument("--et", type=Path)
    parser.add_argument("--sm", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.summary_only:
        from seed.training.historical import build_model
        model = build_model(
            ARCHITECTURES[config["architecture"]], config["input_days"], config["lead_days"],
            args.height, args.width, 7,
            hidden_channels=",".join(map(str, config["hidden_channels"])),
            num_convlstm_layers=len(config["hidden_channels"]),
        )
        model.summary()
        return
    if any(value is None for value in (args.forcing_dir, args.et, args.sm, args.output)):
        parser.error("fitting requires --forcing-dir, --et, --sm, and --output")
    frozen = Path(__file__).resolve().parents[2] / "checkpoints"
    if args.output.resolve() == frozen or frozen in args.output.resolve().parents:
        parser.error("choose an output directory outside checkpoints")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose an empty output directory")
    subprocess.run(training_command(config, args), check=True)


if __name__ == "__main__":
    main()
