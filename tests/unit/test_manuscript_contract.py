import importlib.util
import json
from pathlib import Path

import numpy as np

from seed.dryness.msdi import drought_score
from seed.evaluation.categories import comparison_metrics

ROOT = Path(__file__).resolve().parents[2]


def test_joint_score_matches_historical_float32_stages():
    spec = importlib.util.spec_from_file_location("historical_dryness", ROOT / "apps/api/app/adapt/drought_index.py")
    historical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(historical)
    rng = np.random.default_rng(19)
    et = rng.normal(size=(24, 12)).astype(np.float32)
    sm = rng.normal(size=et.shape).astype(np.float32)
    et[0, 0] = np.nan
    np.testing.assert_array_equal(drought_score(et, sm), historical.drought_from_zscores(et, sm)[0])


def test_usdm_union_excludes_shared_none_cells():
    reference = np.array([[0, 0, 1, 2]])
    prediction = np.array([[0, 0, 2, 2]])
    metrics = comparison_metrics(reference, prediction, np.ones_like(reference, dtype=bool), np.zeros_like(reference))
    assert metrics["area_weighted_exact_agreement_percent"] == 75
    assert metrics["area_weighted_drought_union_exact_agreement_percent"] == 50


def test_selected_training_settings_keep_target_specific_regularization():
    for target in ("et", "sm"):
        for lead in (7, 30, 90):
            config = json.loads((ROOT / f"configs/models/{target}/{lead}day.json").read_text())
            expected_decay = 1e-5 if target == "sm" and lead in (7, 90) else None
            expected_clip = 1.0 if lead == 7 or (target == "sm" and lead == 90) else None
            assert config["weight_decay"] == expected_decay
            assert config["gradient_clip_norm"] == expected_clip
            assert config["use_sm_feature"] == 0


def test_training_command_preserves_endpoint_windows():
    spec = importlib.util.spec_from_file_location("train_selected", ROOT / "scripts/train/train_selected.py")
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    from argparse import Namespace
    args = Namespace(forcing_dir="forcing", et="et.nc", sm="sm.nc", output="output")
    config = json.loads((ROOT / "configs/models/sm/90day.json").read_text())
    command = training.training_command(config, args)
    options = dict(zip(command[3::2], command[4::2], strict=True))
    assert options["--seq_len"] == "135"
    assert options["--horizon"] == "90"
    assert options["--targets"] == "SM"
    assert options["--split_date"] == "2019-01-01"
    assert options["--use_sm_feature"] == "0"


def test_endpoint_window_stops_at_forecast_origin():
    from seed.data.windows import antecedent_indices
    days = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-02-01"))
    start, end = antecedent_indices(days, "2020-01-20", 10, 7)
    assert str(days[start]) == "2020-01-04"
    assert str(days[end]) == "2020-01-13"
    assert end - start + 1 == 10


def test_packed_missing_mask_keeps_each_day_separate():
    from seed.data.windows import unpack_missing
    mask = np.zeros((3, 2, 3, 2), dtype=bool)
    mask[0, 0, 0, 0] = True
    mask[2, 1, 2, 1] = True
    packed = np.packbits(mask.reshape(3, -1), axis=-1, bitorder="little")
    np.testing.assert_array_equal(unpack_missing(packed[1:], 12, (2, 3, 2)), mask[1:])
