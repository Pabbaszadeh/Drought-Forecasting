# SEED: ELM-informed drought forecasting

Research code and supporting artifacts for **Integrating the E3SM Land Model (ELM) and Deep Learning for Drought Forecasting**.

SEED investigates how well convolutional long short-term memory (ConvLSTM) models can predict evapotranspiration (ET) and soil moisture (SM) across the Great Plains from historical meteorological forcing. The study evaluates agreement with ELM, skill relative to persistence and training climatology, comparisons with station and satellite observations, spatial damping, joint ET–SM dryness, and computational cost.

[Methods and reproduction](docs/reproducibility.md) · [Figures and tables](docs/paper-code-map.md) · [Data requirements](docs/data.md) · [Scientific audit](docs/manuscript-audit.md) · [Citation](CITATION.cff)

## Study design

Seven historical forcing fields from the North American Land Data Assimilation System (NLDAS) enter separate ET and SM models. Each model returns one endpoint map at its forecast lead. Inputs end at the forecast origin; no future forcing enters the models.

| Component | Experiment |
|---|---|
| Inputs | Precipitation, air temperature, wind speed, specific humidity, surface pressure, and shortwave/longwave radiation |
| Targets | ELM-derived ET (mm/day); volumetric SM (m³/m³) at approximately 6.2 cm depth |
| Forecast leads | 7, 30, and 90 days, using 10, 45, and 135 days of input history, respectively |
| Model families | Sequence-to-map, encoder-decoder, and autoregressive ConvLSTM; six models selected separately by target and lead |
| Training | 2015–2018 |
| Model selection | 2019 ELM-based validation |
| Independent test | 2020 agreement with ELM, with model selection frozen |
| Observational comparisons | 2019 AmeriFlux, SCAN, MODIS, and SMAP benchmarks |
| Spatial support | Native ELM domain: 140 × 93; padded model grid: 142 × 95 |

The [reproduction guide](docs/reproducibility.md#forecast-contract) specifies endpoint indexing, normalization, model selection, and evaluation masks. The [selected-model table](figures/tables/table02_selected_models.csv) identifies each architecture and original run.

## Results and interpretation

The table below reports pooled **2020 root mean square error (RMSE) against ELM** on the common finite support of SEED, persistence, and training climatology. Lower values indicate closer agreement with ELM. Values are rounded from [Table 4](figures/tables/table04_pooled_metrics.csv), which also contains Kling–Gupta efficiency (KGE), sample counts, model identifiers, and full precision.

| Target | Lead | SEED RMSE | Persistence RMSE | Training-climatology RMSE |
|---|---|---|---|---|
| ET (mm/day) | 7 days | 0.942 | 1.116 | 1.097 |
| ET (mm/day) | 30 days | 1.011 | 1.334 | 1.097 |
| ET (mm/day) | 90 days | 1.077 | 1.813 | 1.097 |
| SM (m³/m³) | 7 days | 0.04247 | 0.03371 | 0.04965 |
| SM (m³/m³) | 30 days | 0.04797 | 0.04759 | 0.04965 |
| SM (m³/m³) | 90 days | 0.05197 | 0.06317 | 0.04965 |

ET improves on both RMSE baselines at all three leads. SM results are mixed: persistence has lower RMSE at 7 and 30 days, and training climatology has lower RMSE at 90 days. Persistence uses an ELM land state available at the forecast origin, while SEED receives meteorological history. KGE rankings can differ from RMSE rankings; both metrics are retained in the source table.

The broader evaluation is organized around these questions:

| Research question | Evidence |
|---|---|
| How well are endpoint fields and their spatial variability reproduced? | [Figures 8–13](docs/paper-code-map.md#figures), [spatial damping results](figures/tables/table05_spatial_damping.csv) |
| How do predictions compare with observations? | [Station metrics](figures/data/observations/insitu_metrics.csv), [satellite metrics](figures/data/observations/satellite_metrics.csv), Figures 4–7 |
| What does concurrent low ET and SM indicate? | [Joint dryness analysis](docs/reproducibility.md#joint-dryness-and-damping), [USDM case-selection evidence](docs/evidence/usdm_2020_case_selection.json), Figures 14–15 |
| What is the cost of producing an ET–SM endpoint pair? | [Runtime measurements](figures/tables/table06_runtime.csv), [allocations and timing boundaries](docs/reproducibility.md#runtime) |

The independent 2020 test measures ELM agreement. Observations were not fitting targets, but their 2019 comparison year was also used for model selection. The joint dryness score is an experimental indicator, not a calibrated drought probability or an official U.S. Drought Monitor forecast. USDM case selection, normalization limitations, spatial support, and the scope of CPU/GPU runtime comparisons are documented in the [scientific audit](docs/manuscript-audit.md).

## Reproduce the research

Start with the six manuscript tables, which can be rebuilt from committed configurations and derived results using Python's standard library:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Pabbaszadeh/Drought-Forecasting.git
cd Drought-Forecasting
python scripts/analysis/build_tables.py --output outputs/tables
```

This rebuilds the table files from archived results; it does not rerun the underlying experiments. The clone command leaves model weights as Git LFS pointers until they are needed for inference.

For metrics and figure workflows, use Python 3.10–3.13 (3.11 recommended) and install the research dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,figures,analysis,test]'
python scripts/evaluate/evaluate_predictions.py tests/fixtures/tiny_predictions.npz \
  --output outputs/tiny_metrics.json
python -m pytest tests/unit tests/integration/test_figure_data.py
```

The tiny fixture checks the evaluation pipeline; it is not a study result. Research workflows run without the web application. Follow the [reproduction guide](docs/reproducibility.md) for figure generation, preprocessing, frozen inference, training, observational comparisons, and runtime verification.

Small derived fields, metric tables, figure images, configurations, and provenance records are included. Six selected checkpoints are tracked with Git LFS. Raw forcing, full ELM archives, curated observational packages, and bulk prediction arrays are external; the [data guide](docs/data.md) lists their layouts and recorded hashes. Full experiment reproduction requires those inputs.

## Repository guide

| Path | Research material |
|---|---|
| [`src/seed/`](src/seed) | Preprocessing, historical training, evaluation metrics, and joint dryness methods |
| [`configs/`](configs) | Selected model settings and evaluation contracts |
| [`checkpoints/`](checkpoints) | Frozen models, normalization statistics, grid, and selection manifest |
| [`scripts/`](scripts) | Data preparation, training, inference, analysis, and runtime workflows |
| [`figures/`](figures) | Manuscript figures, compact analysis inputs, and six result tables |
| [`docs/`](docs) | Reproduction instructions, paper-to-code map, data provenance, and scientific audit |
| [`tests/`](tests) | Research unit tests and integration checks; companion-app checks are separate |

This release follows the September 2026 manuscript, `SEED_Manuscript_20260902 (1).pdf`. The [paper-to-code map](docs/paper-code-map.md) covers its 16 figures and six tables; the manuscript itself is not distributed here. The [release validation record](docs/validation.md) describes the checks performed for that release and their limits.

## Citation and license

Use [CITATION.cff](CITATION.cff) for the manuscript title and authors when citing this work. Source code is provided under the [MIT license](LICENSE); external datasets retain their applicable provider terms.

## Companion visualization

An optional FastAPI/Next.js application provides interactive inspection of ET, SM, and experimental dryness maps. Its installation, data configuration, and browser checks are in the [companion application guide](apps/README.md).
