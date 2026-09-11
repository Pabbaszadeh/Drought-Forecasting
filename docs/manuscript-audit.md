# Manuscript audit

Reference: `SEED_Manuscript_20260902 (1).pdf`. The September manuscript replaces the earlier figure map and its exclusions. The release covers the three supervised ConvLSTM families, six frozen target/lead models, observational comparisons, spatial diagnostics, USDM context, and application.

## Resolved release differences

- Figure numbering expanded from 11 to 16; old exclusions removed.
- Station and satellite analysis scripts added with explicit input/output roots.
- Spatial damping code and saved daily/summary results included.
- Original supervised trainer included; the selected-model command now supports fitting into a separate output directory.
- Selected configs restored from original run records, including weight decay, clipping, scheduler settings, and model-selection ranks.
- Runtime warm-up corrected from one call to 20 calls per target. Timing uses direct model calls followed by host-memory transfer, matching the measured workflow.
- Joint-score float32 intermediate stages restored for parity with the published analysis. Checkpoint normalization is unchanged.

## Differences retained and explained

**Native and model grids.** Section 3.3 gives the native ELM grid as 140 × 93 with 12,741 active cells. The historical trainer crops NLDAS with a one-cell margin, producing the 142 × 95 model grid used by checkpoints and analysis archives. ELM targets are interpolated onto that grid. These supports are not interchangeable. The satellite workflow reports 13,149 static valid model cells; USDM uses 11,276 U.S. land cells. The damping intersections contain 11,271 ET/joint cells and 11,274 SM cells. No arrays were cropped to force agreement with the native-grid description.

**SCAN units.** Section 3.6 describes percent-to-fraction conversion. The supplied curated workbooks already contain fractions in m³/m³. The released script preserves those values and checks the 0–1 range. Dividing them by 100 again would be wrong. Curated files also blank 81 raw zero readings. These exclusions and the instantaneous daily sampling limitation are recorded in the station manifest.

**2019 comparisons.** AmeriFlux, SCAN, MODIS, and SMAP were not used as fitting targets. Their comparison year was used for ELM-based model selection, so they are external observational benchmarks rather than independent-year tests.

**USDM case selection.** The 13 October case was selected partly using SEED–USDM agreement. The source rule first limits candidates to the upper half of annual USDM D1–D4 coverage, then ranks three agreement measures, requiring improvement over 22 December. The 14 April reference minimizes USDM D1–D4 coverage. The manuscript does not spell out the agreement-based selection. Both published dates are retained, with the full rule and 52-date candidate results under `docs/evidence` and `figures/data`. Case agreement should not be read as an unbiased annual accuracy estimate. This selection is separate from the target-selected cases in Figure 14.

**Runtime rounding.** Table 6 reports 479× at 30 days. The saved medians yield 478.451038×, which rounds to 478× at the nearest integer. The release retains the measured values and records the discrepancy rather than changing timings. The 7- and 90-day ratios are 296.916911× and 205.255052×. The 90-day ELM IQR is 79.973223 s in the source summary, while the manuscript prints 80.0 s in Table 6.

**Normalization.** Frozen float32 statistics differ from a more stable recomputation. The historical trainer also fits target statistics on eligible training endpoints, excluding the lead-specific initial window. Checkpoint-compatible values remain unchanged. A corrected numerical training experiment would require retraining and new evaluation.

**Dryness definitions.** The paper uses a circular 31-day training climatology; the dashboard standardizes each target with its saved checkpoint statistics. Both apply fixed tau = 0.4. Neither score is a calibrated drought probability or an official USDM forecast. Separate implementations remain explicit.

## Reproduction limits

- Exact native drawing sources for Figures 1–3 were not found. The release includes their embedded images and a PDF extraction command.
- Raw forcing, ELM archives, station/satellite source packages, full prediction cubes, and training data stay external. Their layouts and recorded hashes are documented. Curated station workbooks and processed satellite TIFFs may require the original data provider; downloading generic products alone will not recreate that curation.
- Frozen checkpoints reproduce inference. Full fitting can differ with hardware and library versions; the release does not claim bitwise retraining parity.
- ELM cases require the matching restart, surface/domain files, compiled E3SM revision, and MPI allocation. The benchmark uses E3SM v3.0.2; its spun-up restart records older ELM revision `67ae4d5d77`. Exact parity with the historical target-generation executable is not established. Included scripts support rerunning the benchmark once its inputs exist.
- ELM initialization, target-generation uncertainty, one independent test year, one training seed, prescribed copula dependence, and untested user outcomes remain study limitations.
