# Companion visualization application

The FastAPI API and Next.js interface provide interactive inspection of SEED endpoint forecasts, model provenance, coordinates, and GeoJSON exports. The [research overview](../README.md) and [reproduction guide](../docs/reproducibility.md) describe the experiments and analyses.

## Requirements

Use Python 3.10–3.13 (3.11 recommended), Node.js 20, and Git LFS. Live application forecasts require a TensorFlow-visible GPU, NASA Earthdata access, the selected checkpoints, and compatible data. See [data requirements](../docs/data.md).

The commands below start from the repository root unless stated otherwise.

## Install

Create and activate the Python environment if one does not already exist:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the application dependencies and retrieve the frozen model weights:

```bash
python -m pip install -e '.[data,ml,api,test]'
git lfs install --local
git lfs pull
cd apps/web
npm ci
cd ../..
```

Set the data-path and model-version variables listed in [`api/.env.example`](api/.env.example) in your shell before starting the API. Replace its example paths with your actual data locations. The file is a configuration reference; merely copying it does not export its variables into the shell. Configure NASA Earthdata access for downloads and verify checkpoint hashes as described in the data guide.

## Run

With the Python environment active, start the API:

```bash
PYTHONPATH=apps/api uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start the frontend from the repository root:

```bash
cd apps/web
npm run dev
```

Open [localhost:3000](http://localhost:3000). If the API uses a different address, set `NEXT_PUBLIC_API_BASE_URL` before building the frontend.

## Scientific interpretation

The dashboard standardizes ET and SM using checkpoint target statistics. The manuscript's joint dryness analysis uses a circular 31-day training climatology. Both apply the prescribed Clayton/Kendall transform with tau = 0.4, but their standardization differs. Dashboard categories should therefore not be substituted for manuscript-analysis values. See [joint dryness and damping](../docs/reproducibility.md#joint-dryness-and-damping).

The indicator describes concurrent low ET and SM. It is not a calibrated drought probability, an official U.S. Drought Monitor forecast, or a validated estimate of agricultural outcomes.

## Application checks

From the repository root, with the Python environment active:

```bash
PYTHONPATH=apps/api python -m pytest tests/integration/api
ruff check apps/api tests/integration/api
```

With the frontend running, use a separate terminal:

```bash
cd apps/web
npm run lint
npm run build
npx playwright install chromium
NODE_PATH="$PWD/node_modules" npx playwright test visual.spec.ts --grep-invert live
```

Browser checks use fixture API responses. The separate live test requires data access and a working GPU inference API. Browser checks exercise interface behavior; research validation is described in the [release validation record](../docs/validation.md).
