# Reproduction

## Forecast contract

Seven input channels, in order: `PRECTmms`, `TBOT`, `WIND`, `QBOT`, `PSRF`, `FSDS`, `FLDS`. Histories of 10, 45, and 135 days pair with leads of 7, 30, and 90 days. For first input index `s`, the target index is `s + L + K - 1`; the last input is `s + L - 1`. No forcing after the forecast origin enters a model.

The native ELM grid is 140 × 93. The model uses the cropped NLDAS grid with a one-cell margin, 142 × 95. ELM targets are regridded onto those coordinates. Keep native, model, U.S. land, and paired finite masks distinct.

## Training and selection

`src/seed/training/historical.py` retains the original supervised trainer. The six JSON files under `configs/models` contain the selected architecture, widths, optimizer settings, random seed, and source-config hash. ET uses autoregressive models at 7 and 90 days and sequence-to-map at 30 days; SM uses encoder-decoder models at every lead.

Fitting uses 2015–2018 target dates and 2019 validation. The masked loss and validation RMSE use physical target units. Each run retains its lowest finite validation-RMSE checkpoint. Target-specific selection averages ordinal ranks of pooled RMSE ascending and KGE descending, then breaks ties by RMSE, KGE, and model ID. The 2020 test does not reselect models.

```bash
python scripts/train/train_selected.py configs/models/et/7day.json \
  --forcing-dir "$SEED_INPUT_ROOT/yearly" \
  --et "$SEED_INPUT_ROOT/ELM_EVAPOTRANSPIRATION_2000_2019.nc" \
  --sm "$SEED_INPUT_ROOT/ELM_SM_2000-2019.nc" \
  --output outputs/training/et_7day
```

The output directory must be empty and outside `checkpoints`. This command was added for reproduction; no selected model was retrained for the release.

Feature statistics use training records only. Target statistics use eligible training endpoints after the lead-specific initial window. Preserve the saved float32 statistics for frozen inference. Normalize raw inputs first, then set nonfinite normalized positions to zero. If using a prefilled aligned archive, restore its saved raw nonfinite mask after normalization. The paper's more stable normalization comparison is a known limitation, not a replacement for checkpoint statistics.


Frozen inference from aligned inputs:

```bash
python scripts/evaluate/infer_endpoint.py --input-root "$SEED_INPUT_ROOT" \
  --target-date 2020-10-10 --lead 7 --output outputs/inference/20201010_7day.npz
```

The command restores the packed raw missing-input mask, applies saved statistics, and writes physical-unit ET and SM. Linear model outputs are retained, including negative ET predictions. ET target preprocessing clips negative target values. It uses the no-leap record index for lead offsets, matching training. It can run on CPU; the interactive application's inference path requires a GPU.

## Metrics and support

`src/seed/evaluation/metrics.py` implements paired finite RMSE and KGE, training day-of-year climatology, raw persistence, anomaly persistence, and signed gains. Persistence carries the latest finite ELM state available at the origin. It has land-state information that SEED does not receive.

Full-year grid-cell metrics require at least 300 valid dates. Daily spatial metrics require at least 100 cells. Pooled benchmark comparisons use the common finite support of observations, SEED, persistence, and training climatology. Gain maps use the separate 141-date interval, 13 August–31 December 2020, and require all 141 paired observations, SEED predictions, and persistence values at a cell.

```bash
python scripts/evaluate/verify_archived_metrics.py --input-root "$SEED_INPUT_ROOT"
python scripts/analysis/insitu_2019.py --input-root "$SEED_INPUT_ROOT"
python scripts/analysis/satellite_2019.py --input-root "$SEED_INPUT_ROOT"
python scripts/analysis/damping_2020.py --input-root "$SEED_INPUT_ROOT"
python scripts/analysis/usdm_2020.py
python scripts/analysis/build_tables.py
```

These commands verify or regenerate analysis from existing predictions. Bulk model inference requires the matching input archives; the data guide identifies them. The station and satellite scripts verify prediction hashes before pairing.

## Joint dryness and damping

The paper score uses a circular 31-day climatology fitted to four no-leap training years, with at least 100 finite samples per cell/day. Standardized ET and SM become normal-CDF marginals. The Clayton parameter is `theta = 2*tau/(1-tau) = 4/3` for prescribed `tau = 0.4`. The Kendall transform is `K(q) = q*(1 + 1/theta) - q**(theta + 1)/theta`; dryness is `Phi(-Phi_inverse(K(q)))`. The implementation retains the original clipping and float32 stages.

Damping compares spatial standard deviation, P95–P5 range, and mean absolute horizontal/vertical gradients per kilometre. Each ratio uses identical cells or edges for SEED and ELM. Cross-lead masks remain fixed for each date. Joint-score support also includes both ET/SM substitution cases. Area fractions use cosine-latitude weights and thresholds 0.90, 0.95, and 0.98 for D2+, D3+, and D4.

The dashboard standardizes ET and SM with checkpoint target statistics. Its fixed Kendall/Clayton transform is an experimental application indicator. It is distinct from the climatology-based analysis. Neither definition estimates crop loss or calibrated drought probability.

## Figures and tables

See `docs/paper-code-map.md` for every figure, table, input, and command. Figures 9–13 retain 900-DPI rendering and PDF companions. The compact archives contain derived metrics rather than daily prediction cubes. The case-map renderer uses compact fields for Figures 8 and 15. Embedded-image extraction reproduces the exact manuscript images when the reference PDF is available.

## Runtime

ELM: four seasonal 2019 initializations, one untimed warm-up per case, three timed repetitions per case/lead; 12 measurements per lead. One node supplies 20 MPI ranks. Timing spans executable launch through validated ET–SM endpoint writing.

SEED: one A40, eight supporting CPU cores, batch one. Each model receives 20 untimed calls, followed by 200 sequential ET-then-SM repetitions ending after host-memory transfer. Input preparation, checkpoint loading, and first-call setup are excluded.

```bash
python scripts/benchmark/benchmark_warm_inference.py \
  --et-model checkpoints/selected_2019/Weekly/target_specific/keras_convlstm_et_best.keras \
  --sm-model checkpoints/selected_2019/Weekly/target_specific/keras_convlstm_sm_best.keras \
  --input data/processed/weekly_model_input.npz \
  --output outputs/runtime/weekly.csv
```

The NPZ must contain `x`, a normalized batch-one history compatible with both checkpoints' input statistics. Verify those statistics before sharing one input. Repeat for 30- and 90-day models with their own history lengths.

ELM commands require a configured case, matching restart/domain/surface inputs, and a Slurm MPI allocation. `E3SM_ROOT` points to the E3SM checkout. The exact source revision and allocations are in `configs/evaluation/runtime.json`.

```bash
python scripts/benchmark/verify_runtime.py
python scripts/benchmark/run_case_repetitions.py --help
python scripts/benchmark/validate_2019_forcing.py --help
python scripts/benchmark/validate_restarts.py --help
python scripts/benchmark/aggregate_results.py --benchmark-root "$SEED_BENCHMARK_ROOT"
```

The last command reads 42 timed run records under `results/runs`. Full timing records and the one-, two-, and four-node scaling summary are under `figures/data/runtime`. CPU ELM integration and GPU SEED inference have different information and timing boundaries; ratios apply to those tested allocations.
