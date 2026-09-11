# SEED drought forecasting

SEED predicts ELM-derived evapotranspiration (ET) and soil moisture (SM) from seven historical NLDAS forcing fields. Separate ConvLSTM models produce endpoint maps at 7, 30, and 90 days. Models were trained on 2015–2018, selected with 2019 data, and tested against ELM output in 2020.

This release follows *Integrating the E3SM Land Model (ELM) and Deep Learning for Drought Forecasting*, manuscript `SEED_Manuscript_20260902 (1).pdf`. It includes the six selected checkpoints, preprocessing and training code, evaluation scripts, station and satellite comparisons, spatial damping analysis, runtime records, and a FastAPI/Next.js map application.

The [manuscript map](docs/paper-code-map.md) covers all 16 figures and six tables. The [audit](docs/manuscript-audit.md) explains differences between manuscript wording, source data, and implementation.

## Setup

Python 3.10–3.13 is supported; Python 3.11 is recommended. The web application uses Node.js 20. Frozen checkpoints require TensorFlow 2.16–2.20 and Git LFS.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,figures,analysis,ml,api,test]'
git lfs pull
cd apps/web
npm ci
cd ../..
```

Raw forcing, full ELM archives, and bulk prediction arrays are external. See [data requirements](docs/data.md) for file layouts, units, curation rules, and recorded hashes.

## Preprocessing and training

The preprocessing commands preserve the historical precipitation aggregation and ELM target conventions.

```bash
python scripts/prepare_data/prepare_nldas.py data/raw/clmforc.nldas.2020-*.nc \
  --output data/processed/clmforc.nldas.2020.daily.nc
python scripts/prepare_data/prepare_elm_targets.py data/raw/elm_history.nc \
  --et-output data/processed/elm_et.nc --sm-output data/processed/elm_sm.nc
python scripts/train/train_selected.py configs/models/et/7day.json --summary-only
```

The selected-model command can also fit a model using the original trainer. [Reproduction instructions](docs/reproducibility.md) give the full command and explain date windows, selection, and normalization. New training outputs must stay separate from the frozen checkpoints.

## Evaluation and figures

Small derived fields, metric tables, and published figure images are included. Figures 9–14 can be regenerated from those fields.

```bash
python scripts/evaluate/evaluate_predictions.py tests/fixtures/tiny_predictions.npz \
  --output outputs/tiny_metrics.json
python scripts/analysis/build_tables.py
python scripts/analysis/usdm_2020.py
python figures/scripts/generate_figures_09_13.py
python figures/scripts/generate_figure14.py
python scripts/evaluate/verify_figure_resolution.py
```

Station, satellite, and damping scripts take `--input-root` and write to `outputs` by default. Their commands and inputs are listed in the [manuscript map](docs/paper-code-map.md).

The 2019 station and satellite comparisons are external observational benchmarks during the model-selection year. The independent 2020 test measures agreement with ELM. The joint dryness score describes concurrent low ET and SM; it is not a calibrated drought probability or an official U.S. Drought Monitor forecast.

## Application

Start the API from the repository root:

```bash
PYTHONPATH=apps/api uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd apps/web
npm run dev
```

Live forecasts require a TensorFlow-visible GPU and NASA Earthdata access. The dashboard provides ET, SM, and joint dryness layers, model provenance, coordinate inspection, and GeoJSON export. Set the data paths shown in `apps/api/.env.example` in your shell before starting the API. Set `NEXT_PUBLIC_API_BASE_URL` before building the frontend if the API uses a different address.

The dashboard uses checkpoint target statistics for its experimental dryness categories. The paper analysis uses a circular training climatology. [Reproduction instructions](docs/reproducibility.md) explain the distinction.

## Checks

```bash
PYTHONPATH=apps/api pytest tests/unit tests/integration
ruff check src scripts figures apps/api tests
python scripts/evaluate/verify_figure_resolution.py
cd apps/web
npm run lint
npm run build
npx playwright install chromium
NODE_PATH="$PWD/node_modules" npx playwright test visual.spec.ts --grep-invert live
```

Browser tests need a running frontend. They use fixture API responses; the separate live test requires data access and a working inference API. See [release validation](docs/validation.md) for checks performed on this update.

## Citation

Author and manuscript metadata are in [CITATION.cff](CITATION.cff). The existing license and Git history are preserved.
