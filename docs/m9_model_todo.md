# Next Model (M9) — GPU Flow & Transport TODOs

Planned upgrades to bundle into the next full GPU flow/transport rebuild (**M9**, succeeding **M8a**). None of these block the current M8a release or the browser-side Capture Zone water-quality estimator (`static/capture_water_quality.js`).

## 1. Feed Outside-Survey Unsewered Parcels (`outside_gap_points`) into the 3D Valley Nitrate Run
- **Why:** The M8a valley nitrate transport run (`scripts/run_gpu_valley_1915_2026.py`) was built before `scripts/build_wastewater_polygons.py` inventoried improved unsewered parcels outside the 2015–2018 Teton County septic survey hull (`data/wastewater_gap_summary.json` → `outside_gap_points`, `675` points on active aquifer cells). Today those parcels are counted in the Capture Zone estimator (`static/capture_water_quality.js`) and Wastewater Polygons map (`#wastewater`), but do not yet contribute loading inside `data/valley_plumes_2026_init.bin`.
- **Implementation notes:**
  - Ingest deduplicated `outside_gap_points` (and optionally post-2018 `vacant_built` / `multi_addr_septic` reconciliation weights) into `scripts/run_gpu_valley_1915_2026.py` with the same per-site DTW/geology vadose attenuation and hillside slope-diversion (`f_perc`) logic used in `static/capture_water_quality.js`.
  - Verify existing calibrated submodels (`run_gpu_south_park_n.py`, `run_gpu_fish_creek_n.py`, `run_gpu_hoback_nitrate.py`) remain within all acceptance gates and avoid double-counting against submodel splices or active `uic_5f` commercial septics (within 60 m).

## 2. Add a Native 3D Conservative `"% Wastewater"` Tracer to the GPU Transport Solver
- **Why:** Today, `% water from septic / injection sites` is computed on the fly in the browser via a 2D backward-capture advection-path-density estimator (`static/capture_zone.js` + `static/capture_water_quality.js`). Adding an explicit conservative liquid-volume tracer (separate domestic septic vs. Class V `5D`/WWTP injection channels, or combined) directly to the 3D GPU PDE solver would capture full 3D vertical mixing across layers, gaining/losing river exchange, and sharp hydraulic-conductivity contacts with zero 2D Monte Carlo dispersion noise—and enable a valley-wide `"% Wastewater"` map layer.
- **Implementation notes:**
  - Solve conservative effluent volume fraction (unit source concentration `1.0` weighted by percolation-delivered flow `Q * f_perc * f_ET`, zero decay/denitrification) alongside the existing 6 contaminants in `scripts/run_gpu_valley_1915_2026.py`.
  - Keep initial `#map` gzip load under the `1 MiB` (`1,048,576 B`) budget in `data/deploy_manifest.json` (store as on-demand binary or compact quantized channel in `VPL1`).
  - Cross-check against the browser Capture Zone estimator across Wilson, Teton Village/TVWSD, Hoback Bench, South Park, and foothill margins.

## 3. Clean Up Unattributed `pfas_est` Screening Points North of Jackson (Hwy 189 Streak)
- **Why:** Track 1 (`holistic`) of `data/valley_plumes_2026_init.bin` currently shows a ~2.8 km PFAS streak north of Jackson along Hwy 189 (up to `3.25 ppt` around `43.506, -110.760`) driven by three unattributed hardcoded `pfas_est` screening points and a `weight=700` assignment on Flat Creek Motel (`uic_13-119`) in `scripts/run_gpu_valley_1915_2026.py`, while Track 0 (`strict` verified AFFF) is `0.00 ppt` there.
- **Implementation notes:**
  - Audit and remove or properly source/attribute the hardcoded `pfas_est` points and `uic_13-119` weight in `scripts/run_gpu_valley_1915_2026.py` before regenerating `valley_plumes_2026_init.bin`.
  - Keep verified Jackson Hole Airport AFFF (`jac_afff_pfas`) calibration intact (and revisit cross-river West Bank dispersion if new private well PFAS samples become available—see `docs/pfas_high_core_falsification.md`).

## Verification Checklist for M9 Rebuild
- Re-run blind holdout flow & transport evaluations (`scripts/eval_holdout_flow.py` + `scripts/render_m8_ensemble_report.py` / successor) and confirm no regression on valley-floor wells, streams, or submodel gates.
- Regenerate `data/valley_plumes_2026_init.bin`, `data/valley_30yr_summary.json`, `data/model_testing_summary.json`, and `data/deploy_manifest.json`.
- Run full test suites:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s tests -p "*_test.py" -v
  node --test tests/*.mjs
  ```
