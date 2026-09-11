# Data requirements

## NLDAS forcing

Acquire hourly NLDAS forcing through NASA Earthdata or an institutional archive authorized for your use. The required variables, in training order, are `PRECTmms`, `TBOT`, `WIND`, `QBOT`, `PSRF`, `FSDS`, and `FLDS`. Expected monthly names are `clmforc.nldas.YYYY-MM.nc`. A no-leap year has 8,760 hourly records.

`scripts/prepare_data/prepare_nldas.py` applies a float32 sum across each 24-hour block for `PRECTmms` and a float32 mean for the other six fields. Missing values remain missing, except that NumPy's historical `nansum` behavior makes an all-missing precipitation block zero. Coordinates are checked before model-grid alignment.

Checksums are acquisition-specific and are not asserted for raw NLDAS files in this release. Record `sha256sum` values immediately after download and retain the provider manifest with the data.

## ELM targets

The required daily ELM history variables are `QSOIL`, `QVEGE`, `QVEGT`, and `H2OSOI`, with `lat`, `lon`, `time`, and `levgrnd`. ET is the signed component sum converted from mm/s to mm/day, then clipped below zero. SM uses zero-based `H2OSOI` index 2 at approximately 0.06225858 m and remains in volumetric units.

Expected processed names are:

- `ELM_EVAPOTRANSPIRATION_2000_2020.nc`
- `ELM_SM_2000_2020.nc`
- `clmforc.nldas.YYYY.nc`

The full ELM and NLDAS archives are intentionally absent. Small figure metric archives and the model grid are committed under `figures/data` and `checkpoints/grid`.

## Splits and alignment

Training targets span 2015-2018, model selection uses 2019, and the independent test uses 2020. Leap day is removed. Input and target grids must share the same date order after bilinear alignment. Interpolation does not fill a cell when any required source corner is missing. Evaluation always uses the exact paired finite intersection.

## Checkpoint integrity

The six model JSON files contain checkpoint SHA-256 values. Verify them with:

```bash
sha256sum checkpoints/selected_2019/*/target_specific/*.keras
```

Normalizer hashes are listed in `checkpoints/selection_manifest.json`.

## External analysis inputs

Set `SEED_INPUT_ROOT` to a directory with the following source-relative layout. Analysis outputs go to the checkout's `outputs` directory unless `--output` is supplied.

| Path under input root | Contents |
|---|---|
| `AmeriFlux_ET.zip` | Curated corrected daily latent heat, station coordinates, and source metadata |
| `SCAN_SM.zip` | Curated 2-inch SM workbooks, coordinates, and raw records used for QC accounting |
| `satellite_validation/data/smap_2019/SMAP_AMPM_avg_2019_*.nc` | Available daily 9-km SMAP observations |
| `satellite_validation/data/modis_2019/MOD16A2GF_ET_2019_*.tif` | Processed EPSG:4326 ET rasters, 46 composite bands |
| `SMAP_Archive.zip`, `Archive.zip` | Original supplied satellite packages; hashes retained by the satellite workflow |
| Paths listed in `configs/evaluation/observations_2019.json` | Six frozen 2019 endpoint prediction archives, with exact hashes |
| `independent_holdout_2020/metrics/analysis_arrays/{et,sm}_{7,30,90}d_analysis.npz` | Full 365-date target, prediction, persistence, and climatology arrays |
| `watershed_gnn/datasets/daily_aligned_watershed.npz` | Shared aligned data artifact; `grid_targets[:1460]` provides the 2015–2018 climatology. This historical filename does not imply a GNN model in the release. |
| `independent_holdout_2020/data/aligned_2019_context_2020_test.npz` | Aligned forcing with 2019 context for full-year 2020 inference |
| `independent_holdout_2020/data/raw_nldas_nonfinite_mask_2019_2020.npz` | Raw missing-input mask required for checkpoint-compatible normalization |

Station/satellite package hashes, model IDs, metrics, and filtering diagnostics are preserved in `docs/evidence`. Source-relative paths describe external artifacts; they are not claims that those files are committed. Provider downloads alone may not reproduce the supplied curation. Request the original curated packages or reproduce and document their preprocessing before comparing checksums.

AmeriFlux latent heat is converted from W/m² to mm/day using 2.45 MJ/kg. Negative ET is clipped; one value above 15 mm/day is excluded. Co-located towers are averaged by cell/day. SCAN workbooks already contain volumetric fractions, so no second percent conversion is applied. Values outside 0–1 and missing records are excluded. There are 4,167 ET and 6,466 SM pairs per lead.

SMAP observations are averaged within the nearest model cell and matched by exact day. Its 37 missing 2019 dates remain missing. MODIS rasters are area-averaged into model-cell footprints; daily predictions are averaged over the matching composite intervals. The supplied ET rasters are already scaled to daily units using eight-day divisors; only the final five-day composite receives the `8/5` correction. Do not apply this correction blindly to a differently processed product. Each lead has 585,911 MODIS pairs and 1,493,009 SMAP pairs. Metrics use all finite pairs, including values outside the plotting bounds.

## USDM inputs and support

The two-case category/score cache is included as `figures/data/usdm_2020.npz`. Official polygons can be downloaded from the URLs in `docs/evidence/usdm_2020_case_selection.json` and checked with:

```bash
python scripts/analysis/usdm_2020.py --usdm-dir data/raw/usdm
```

Use filenames `usdm_20201013.json` and `usdm_20200414.json`. Rasterization tests grid-cell centres against the official polygons. The cache retains the original U.S. land mask, scores, categories, dates, and common finite support. Annual coverage and agreement candidate tables document case selection.

## Grid and normalization notes

The checkpoints operate on a 142 × 95 NLDAS crop with a one-cell margin around the native 140 × 93 ELM domain. Do not substitute native-grid dimensions for model input dimensions. Saved normalizers and the raw nonfinite mask are part of the inference contract. See `docs/manuscript-audit.md` for support counts and the known float32-statistics limitation.
