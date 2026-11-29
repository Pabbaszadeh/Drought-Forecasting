# Manuscript map

Reference: `SEED_Manuscript_20260902 (1).pdf`, 27 pages. Figure and table numbers below follow that file. The manuscript itself is not distributed.

## Methods

| Section | Implementation and inputs | Command or output |
|---|---|---|
| 3.1, endpoint contract | `configs/models/{et,sm}/*.json`; seven historical NLDAS channels | `python scripts/train/train_selected.py configs/models/et/7day.json --summary-only` |
| 3.2, three ConvLSTM families | `src/seed/training/historical.py`; original fitting and model builders | Same command; full fitting command in `docs/reproducibility.md` |
| 3.3, forcing and targets | `src/seed/data/{nldas,elm}.py`; external hourly forcing and ELM history | `python scripts/prepare_data/prepare_nldas.py --help`; `python scripts/prepare_data/prepare_elm_targets.py --help` |
| 3.4, normalization and fitting | `src/seed/training/historical.py`; frozen statistics under `checkpoints/selected_2019` | `python scripts/train/train_selected.py --help`; selected settings and selection rule in each model config |
| 3.5, continuous metrics and baselines | `src/seed/evaluation/metrics.py`; endpoint arrays, training climatology, origin states | `python scripts/evaluate/evaluate_predictions.py --help`; saved metrics under `figures/data` |
| 3.5, spatial damping | `scripts/analysis/damping_2020.py`; six external analysis cubes, training target archive, published USDM land mask | `python scripts/analysis/damping_2020.py --input-root "$SEED_INPUT_ROOT"`; outputs under `outputs/damping` |
| 3.6, station comparisons | `scripts/analysis/insitu_2019.py`; AmeriFlux/SCAN archives and locked 2019 predictions | `python scripts/analysis/insitu_2019.py --input-root "$SEED_INPUT_ROOT"` |
| 3.7, satellite comparisons | `scripts/analysis/satellite_2019.py`; SMAP, MODIS, and locked 2019 predictions | `python scripts/analysis/satellite_2019.py --input-root "$SEED_INPUT_ROOT"` |
| 3.8, joint dryness | `src/seed/dryness/msdi.py`; 2015–2018 circular climatology and paired endpoint maps | `circular_climatology`, `score_fields`; exercised by damping analysis |
| 3.9, application | `apps/api`, `apps/web`; checkpoint statistics, frozen models, NLDAS history | Setup and checks in the [companion application guide](../apps/README.md); browser tests under `tests/browser` |
| 3.10, runtime | `scripts/benchmark`; external ELM cases and model-ready inputs | `run_case_repetitions.py`, `benchmark_warm_inference.py`, `aggregate_results.py`; see `docs/reproducibility.md` |
| 4.7, USDM context | `src/seed/evaluation/categories.py`; published two-case cache and optional official polygons | `python scripts/analysis/usdm_2020.py`; selection evidence under `docs/evidence` |

## Figures

Files below are under `figures/final`. Commands run from the repository root. Analysis scripts write to `outputs` by default. Figure renderers have their own output defaults; the [archived-results workflow](reproducibility.md#start-with-archived-results) passes explicit output paths to keep regenerated Figures 9–14 separate from the committed images.

| Figure | Output stem | Inputs and reproduction |
|---|---|---|
| 1, experiment design | `figure01_experiment_design` | Embedded manuscript image; extraction command below. Contracts in model configs. |
| 2, architectures | `figure02_convlstm_architectures` | Embedded manuscript image; extraction command below. Builders in `src/seed/training/historical.py`. |
| 3, domain | `figure03_study_domain` | Embedded manuscript image; extraction command below. Grid in `checkpoints/grid/model_grid.npz`. |
| 4, AmeriFlux ET | `figure04_ameriflux_et` | `scripts/analysis/insitu_2019.py`; station archives and six locked 2019 predictions |
| 5, SCAN SM | `figure05_scan_sm` | Same command; pairing, units, and exclusions in `docs/data.md` |
| 6, MODIS ET | `figure06_modis_et` | `scripts/analysis/satellite_2019.py`; exact composite intervals and area-averaged cells |
| 7, SMAP SM | `figure07_smap_sm` | Same command; exact available dates and cell-day averaging |
| 8, endpoint maps | `figure08_endpoint_fields` | `python figures/scripts/generate_case_maps.py --figure 8`; compact 10 October fields in `figures/data/endpoint_fields_2020.npz` |
| 9, temporal RMSE | `figure09_gridcell_temporal_rmse` | `python figures/scripts/generate_figures_09_13.py`; compact `figures/data/{et,sm}_*d_analysis.npz` |
| 10, temporal KGE | `figure10_gridcell_temporal_kge` | Same command and inputs |
| 11, RMSE gain | `figure11_rmse_gain_vs_persistence` | Same command; 141 common endpoint dates |
| 12, KGE gain | `figure12_kge_gain_vs_persistence` | Same command; positive gain favors SEED |
| 13, daily spatial metrics | `figure13_daily_spatial_metrics` | Same command; 28 September–27 October interval preserved |
| 14, joint dryness | `figure14_joint_et_sm_dryness` | `python figures/scripts/generate_figure14.py`; compact dry/wet fields in `figures/data/figure14_joint_dryness_fields.npz` |
| 15, USDM categories | `figure15_usdm_comparison` | `python figures/scripts/generate_case_maps.py --figure 15`; `figures/data/usdm_2020.npz`; metrics from `scripts/analysis/usdm_2020.py` |
| 16, application | `figure16_application` | Embedded manuscript screenshot; `apps/web` and `tests/browser/visual.spec.ts` for current application checks |

Figures 1–8, 15, and 16 were extracted directly from the reference PDF without resampling. Their source pages, pixel dimensions, and hashes are in `docs/evidence/manuscript-figure-extraction.json`. Native drawing sources for Figures 1–3 were not identified; extraction reproduces their published appearance:

```bash
python figures/scripts/extract_manuscript_figures.py "$SEED_MANUSCRIPT" --output outputs/manuscript_figures
```

Figures 9–14 retain the existing release's derived-data renderings under corrected filenames. Regeneration can differ in fonts or layout across library versions. The compact inputs retain the scientific values. Case-map rendering regenerates the maps; extraction recovers the exact manuscript layout.

## Tables

Run `python scripts/analysis/build_tables.py --output outputs/tables` to rebuild the six tables separately from the committed versions. CSVs under `figures/tables` retain source precision and useful identifiers; they are not rounded transcriptions of the PDF.

| Table | Output | Source |
|---|---|---|
| 1, input lengths and leads | `table01_prediction_contracts.csv` | Six selected model configs |
| 2, selected architectures | `table02_selected_models.csv` | Same configs, including original model IDs |
| 3, runtime allocations | `table03_runtime_allocations.csv` | `configs/evaluation/runtime.json` |
| 4, pooled RMSE/KGE | `table04_pooled_metrics.csv` | `figures/data/canonical_2020_metrics.csv` |
| 5, spatial damping | `table05_spatial_damping.csv` | `figures/data/damping/damping_summary.csv` |
| 6, endpoint latency | `table06_runtime.csv` | `figures/data/runtime/elm_ml_runtime_comparison_summary.csv` |

See `docs/manuscript-audit.md` for discrepancies, provenance limits, and work that still requires external data or hardware.
