#!/usr/bin/env python3
"""Run frozen ET and SM models on one archived forcing window."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from seed.data.nldas import FORCING_VARIABLES
from seed.data.windows import antecedent_indices, unpack_missing


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--target-date", required=True)
    parser.add_argument("--lead", type=int, choices=[7, 30, 90], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import tensorflow as tf

    from seed.training.historical import TakeLastTimestep, TileToHorizon

    configs = [json.loads((root / f"configs/models/{target}/{args.lead}day.json").read_text()) for target in ("et", "sm")]
    data_root = args.input_root / "independent_holdout_2020/data"
    with np.load(data_root / "aligned_2019_context_2020_test.npz", allow_pickle=False) as archive:
        days = archive["days"].astype("datetime64[D]")
        if tuple(archive["input_variables"].astype(str)) != FORCING_VARIABLES:
            raise ValueError("forcing channel order differs from checkpoints")
        start, end = antecedent_indices(days, args.target_date, configs[0]["input_days"], args.lead)
        window = archive["grid_inputs"][start:end + 1][None].astype(np.float32)
        lat, lon = archive["lat"], archive["lon"]
    with np.load(data_root / "raw_nldas_nonfinite_mask_2019_2020.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["days"].astype("datetime64[D]"), days)
        count = int(archive["flat_size"])
        missing = unpack_missing(archive["nonfinite_mask_packed"][start:end + 1], count,
                                 (142, 95, 7), str(archive["bitorder"]))[None]
    fields = {"date": np.array(args.target_date), "lat": lat, "lon": lon}
    for config in configs:
        checkpoint = root / config["checkpoint"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != config["checkpoint_sha256"]:
            raise ValueError("checkpoint hash mismatch; run git lfs pull")
        with np.load(root / config["normalization"], allow_pickle=False) as norms:
            mu, sd = norms["input_mu"], norms["input_sd"]
            if not np.isfinite(mu).all() or not np.isfinite(sd).all() or np.any(sd <= 0):
                raise ValueError("invalid checkpoint normalization")
            inputs = np.nan_to_num(np.where(missing, 0.0, (window - mu) / sd)).astype(np.float32)
            target_mu, target_sd = norms["target_mu"], norms["target_sd"]
        model = tf.keras.models.load_model(
            checkpoint, compile=False, safe_mode=False,
            custom_objects={"TakeLastTimestep": TakeLastTimestep, "TileToHorizon": TileToHorizon},
        )
        predicted = model(tf.convert_to_tensor(inputs), training=False).numpy()
        if predicted.shape != (1, 142, 95, 1) or not np.isfinite(predicted).all():
            raise ValueError("invalid endpoint output")
        values = (predicted[0, ..., 0] * target_sd + target_mu).astype(np.float32)
        fields[config["target"].lower()] = values
        print(config["target"], args.lead, args.target_date, "finite endpoint", flush=True)
        tf.keras.backend.clear_session()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **fields)
    metadata = {"target_date": args.target_date, "lead_days": args.lead,
                "input_start": str(days[start]), "input_end": str(days[end]),
                "models": [{"target": c["target"], "model_id": c["model_id"], "checkpoint_sha256": c["checkpoint_sha256"]} for c in configs]}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
