# Release validation

Validated against remote `main` at `28674dd`, using the September manuscript and local source archives. Checkpoints and normalizers were preserved.

## Completed

- 22 Python unit/integration tests: preprocessing, metrics, dryness, model metadata, hashes, map features, endpoint indexing, and packed missing-input masks.
- All six LFS checkpoints downloaded, SHA-256 verified, and loaded in TensorFlow. Input shapes match their history length × 142 × 95 × 7; output shape is 142 × 95 × 1. Frozen ET/SM input statistics match within each lead.
- CPU inference on the real 10-day history ending 3 October 2020, producing 7-day ET and SM endpoints for 10 October. Both outputs finite. Maximum differences from archived GPU predictions: 0.00069046 mm/day for ET and 0.00013143 m³/m³ for SM. This is a functional check, not a timing benchmark or bitwise reproduction claim.
- All six 2020 model/lead combinations checked against full archived arrays: pooled SEED/persistence/climatology scores, temporal grid-cell metrics, daily spatial metrics, and 141-date gain maps.
- Station and satellite workflows rerun from the supplied archives and locked predictions. Counts and RMSE/KGE/correlation agree with saved results.
- Damping workflow rerun from full endpoint and training arrays. Daily ratios, summaries, substitutions, and category areas agree with saved values to floating-point precision; maximum absolute difference below 1.4e-15.
- USDM category metrics recomputed from the two-case cache. Official polygon rasterization checked against the cached categories.
- Runtime medians, IQRs, p95s, speed ratios, and node-scaling efficiencies recomputed from saved repetitions.
- Six table files regenerated. Figures 8–15 rendered from compact fields; Figures 9–13 pass the existing 600-effective-DPI check at 5.04-inch display width.
- Frontend lint and production build passed. Browser checks covered desktop/mobile layout, all lead selections, selected-model metadata, fixture forecast completion, layer switching, and coordinate inspection. The separate export check downloads and parses ET GeoJSON.
- Live API metadata, timescale, and latest-NLDAS-date requests returned HTTP 200. The browser rendered the landing page and dashboard without reported page errors; forecast controls enabled after availability loaded.
- Python lint, compilation, and final diff checks passed.

## Not run

- Full retraining or new model selection.
- Full-year inference regeneration; the full-year checks used archived predictions.
- Live GPU forecast completion through the application. TensorFlow reported no visible GPU; the application's inference path requires one. Browser forecast responses used fixtures, and real model inference was checked separately on CPU.
- New ELM integrations, A40 latency measurements, or MPI scaling runs. Runtime checks used the published repetition records.

The manuscript audit records scientific discrepancies and external-data requirements. No reported manuscript values were fabricated or forced into agreement.
