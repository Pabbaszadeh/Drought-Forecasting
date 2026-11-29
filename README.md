# SEED drought forecasting

SEED predicts evapotranspiration (ET) and soil moisture (SM) across the Great Plains from past weather. The models learn from simulations produced by the E3SM Land Model (ELM). The study tests how closely their forecasts match ELM output and where they improve on simple baselines.

This repository accompanies *Integrating the E3SM Land Model (ELM) and Deep Learning for Drought Forecasting*.

[Methods](docs/reproducibility.md) · [Data](docs/data.md) · [Figures and tables](docs/paper-code-map.md) · [Citation](CITATION.cff)

## How the models work

SEED uses convolutional long short-term memory (ConvLSTM) networks. Each model takes seven daily weather fields from the North American Land Data Assimilation System (NLDAS) and predicts one ET or SM map for a future date. Inputs contain only weather from the forecast origin and earlier.

| Forecast lead | Weather history |
|---|---|
| 7 days | 10 days |
| 30 days | 45 days |
| 90 days | 135 days |

The models were trained on 2015–2018 data and selected using 2019 validation. The six selected models were then evaluated against 2020 ELM output without further selection. The [methods](docs/reproducibility.md#forecast-contract) explain preprocessing and evaluation, and the [model table](figures/tables/table02_selected_models.csv) records the chosen architectures.

## Results

The table gives pooled root mean square error (RMSE) against ELM for 2020. Each comparison uses the same grid cells and dates with finite values in ELM and every forecast. Lower values mean closer agreement with ELM.

| Target | Lead | SEED RMSE | Persistence RMSE | Training-climatology RMSE |
|---|---|---|---|---|
| ET (mm/day) | 7 days | 0.942 | 1.116 | 1.097 |
| ET (mm/day) | 30 days | 1.011 | 1.334 | 1.097 |
| ET (mm/day) | 90 days | 1.077 | 1.813 | 1.097 |
| SM (m³/m³) | 7 days | 0.04247 | 0.03371 | 0.04965 |
| SM (m³/m³) | 30 days | 0.04797 | 0.04759 | 0.04965 |
| SM (m³/m³) | 90 days | 0.05197 | 0.06317 | 0.04965 |

SEED has lower ET RMSE than both baselines at every lead. For SM, persistence has lower RMSE at 7 and 30 days, and training climatology has lower RMSE at 90 days. Persistence carries forward the latest ELM state, giving it land-state information that SEED does not receive. The [full results](figures/tables/table04_pooled_metrics.csv) include unrounded values and Kling–Gupta efficiency scores.

These numbers describe agreement with ELM. Separate comparisons with [station observations](figures/data/observations/insitu_metrics.csv) and [satellite data](figures/data/observations/satellite_metrics.csv) cover 2019, the same year used for model selection.

The [spatial analysis](figures/tables/table05_spatial_damping.csv) measures how much spatial variation the predictions lose. A [joint dryness score](docs/reproducibility.md#joint-dryness-and-damping) combines low ET and SM, though it has not been calibrated as a drought probability. The [study audit](docs/manuscript-audit.md) explains the choice of U.S. Drought Monitor comparison dates and other limitations. The [runtime comparison](docs/reproducibility.md#runtime) specifies the CPU and GPU allocations and what each timing includes.

## Reproducing the results

You can rebuild the paper's six tables from the saved results using Python's standard library.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Pabbaszadeh/Drought-Forecasting.git
cd Drought-Forecasting
python scripts/analysis/build_tables.py --output outputs/tables
```

This rebuilds the tables from archived experiments. The clone skips model weights, which can be downloaded later with Git LFS.

For analysis and figure generation, use Python 3.10–3.13. Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,figures,analysis,test]'
python -m pytest tests/unit tests/integration/test_figure_data.py
```

The [reproduction guide](docs/reproducibility.md) has commands for running the models and regenerating figures. It also explains which checks use archived predictions and which require new model runs.

Derived figure data and result tables are included here. Selected model weights are stored with Git LFS. Repeating the full experiments requires external weather and ELM data, along with curated observation packages for the station and satellite comparisons. The [data guide](docs/data.md) lists the files needed for each analysis.

## Finding the code

| Directory | Contents |
|---|---|
| [`src/seed/`](src/seed) | Model training and scientific methods |
| [`configs/`](configs) | Settings for the selected models and evaluation |
| [`checkpoints/`](checkpoints) | Saved model weights and normalizers |
| [`scripts/`](scripts) | Commands for data preparation and experiments |
| [`figures/`](figures) | Paper figures and their underlying data |
| [`docs/`](docs) | Reproduction instructions and study records |
| [`tests/`](tests) | Checks for the research code and application |

An [optional map viewer](apps/README.md) lets you inspect model outputs interactively.

## Paper and citation

This release follows the September 2026 manuscript. The [figure guide](docs/paper-code-map.md) maps its 16 figures and six tables to the code. The manuscript itself is not included. The [validation record](docs/validation.md) describes the checks completed for that release.

Use [CITATION.cff](CITATION.cff) when citing the work. The code is licensed under [MIT](LICENSE). External datasets retain their provider terms.
