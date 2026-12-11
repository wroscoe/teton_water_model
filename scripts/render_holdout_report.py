#!/usr/bin/env python3
"""Render a standalone Tufte warm-paper HTML dashboard for the Holdout Evaluation Suite."""

from __future__ import annotations

import html
import json
from pathlib import Path

RUN_DIR = Path("/hd2/cache/powjh-water-map/eval_runs")
RIVER_JSON = Path("/hd2/data/powjh-water-map/eval_vault/river_validation/empirical_reach_balances.json")


def esc(v) -> str:
    return html.escape(str(v if v is not None else "—"))


def fmt(v, dec=2) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{dec}f}"
    except Exception:
        return str(v)


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="pill pill-{kind}">{esc(text)}</span>'


def main() -> None:
    flow = json.loads((RUN_DIR / "flow_ablation_results.json").read_text())
    tr = json.loads((RUN_DIR / "transport_holdout_results.json").read_text())
    rivers = json.loads(RIVER_JSON.read_text()) if RIVER_JSON.exists() else []

    models = flow["models"]
    model_order = [
        ("M0_naive_idw_4km", "M0 · Naive IDW Baseline (Dev 75% DTW only)"),
        ("M1_uncalibrated_prior", "M1 · Uncalibrated 9-Zone MODFLOW Prior"),
        ("M2_stage1_zonal", "M2 · Stage-1 Zonal Calibration (leaked 100% wells)"),
        ("M3_production_1km_cv", "M3 · Production Archive (1 km CV, leaked)"),
        ("M3_clean_4km_from_M1", "M3-Clean · Leak-Free Spatial-K from M1 (4 km Dev)"),
        ("M3_clean_4km_from_M2", "M3-Clean · Spatial-K from M2 (4 km Dev)"),
        ("M3_temporal_pre2017", "M3-Temporal · Trained <=2016 -> Blind 2017-2025"),
        ("M4_river_constrained_4km", "M4 · Experiment: Empirical USGS River Bounds (4 km Dev)"),
        ("M4_prod_new_leakfree", "NEW PROD · Leak-Free Grid/GHB + Nested 4 km CV + M4 River Bounds"),
    ]

    flow_rows = []
    for key, label in model_order:
        m = models.get(key)
        if not m:
            continue
        uo = m["usgs_outer_4km"]
        wo = m["wseo_outer_4km"]
        ut = m["usgs_inner_train"]
        wp = m["wseo_post2016"]
        gu = m["gradients_usgs_all"]
        go = m["gradients_usgs_outer"]
        sf = m.get("stream_flux_cfs") or {}
        overfit = round(uo["medae_ft"] / max(ut["medae_ft"], 0.1), 2) if uo.get("medae_ft") and ut.get("medae_ft") else None
        fc_v = sf.get("fish_creek")
        fl_tot = round((sf.get("flat_creek_upper", 0) + sf.get("flat_creek_lower", 0)), 1) if sf else None
        sl_v = sf.get("snake_lower")
        flow_rows.append(f"""
          <tr>
            <td><strong>{esc(label)}</strong></td>
            <td class="num">{fmt(uo.get('medae_ft'))} / {fmt(uo.get('rmse_ft'), 1)}</td>
            <td class="num">{fmt(wo.get('medae_ft'))} / {fmt(wo.get('rmse_ft'), 1)}</td>
            <td class="num">{fmt(wp.get('medae_ft'))}</td>
            <td class="num">{fmt(overfit)}&times;</td>
            <td class="num">{fmt(gu.get('median_angle_err_deg'), 1)}&deg; ({fmt(go.get('median_angle_err_deg'), 1)}&deg;)</td>
            <td class="num">{fmt(m.get('jac_grad_jh1_jh3'), 5)}</td>
            <td class="num">{fmt(fc_v, 0)} / {fmt(fl_tot, 0)} / {fmt(sl_v, 0)}</td>
          </tr>
        """)

    # LOSO Sub-Basin Table
    loso_rows = []
    for basin, rec in (flow.get("loso_subbasin") or {}).items():
        for mk, mlabel in [("M0_naive_idw", "M0 Naive IDW"), ("M1_uncalibrated", "M1 Uncalibrated Prior"), ("M3_loso_from_M1", "M3 Leak-Free Spatial-K")]:
            b = rec[mk]
            uh = b["usgs_holdout"]
            wh = b["wseo_holdout"]
            gr = b.get("gradients_holdout") or {}
            loso_rows.append(f"""
              <tr>
                <td><strong>{esc(basin)}</strong></td>
                <td>{esc(mlabel)}</td>
                <td class="num">{fmt(uh.get('medae_ft'))} ft (RMSE {fmt(uh.get('rmse_ft'), 1)}, n={uh.get('n')})</td>
                <td class="num">{fmt(wh.get('medae_ft'))} ft (RMSE {fmt(wh.get('rmse_ft'), 1)}, n={wh.get('n')})</td>
                <td class="num">{fmt(gr.get('median_angle_err_deg'), 1)}&deg;</td>
              </tr>
            """)

    # River Mass Balance Table
    prod_sf = models["M3_production_1km_cv"]["stream_flux_cfs"]
    m4_sf = (models.get("M4_prod_new_leakfree") or models.get("M4_river_constrained_4km") or {}).get("stream_flux_cfs") or {}
    river_compare = [
        ("Fish Creek (13016450)", "39–42 cfs winter baseflow (35 cfs net above Granite Ck; ~18 cfs Nov synoptic gain)", f"{prod_sf['fish_creek']:+.1f} cfs (gaining)", f"{m4_sf.get('fish_creek', 0):+.1f} cfs", "FAIL (4.7x high)" if abs(prod_sf['fish_creek']) > 90 else "PASS"),
        ("Flat Creek Total (13018000->13018350->13018500)", "45–55 cfs winter net GW baseflow (+24 cfs paired gain through Jackson)", f"{prod_sf['flat_creek_upper'] + prod_sf['flat_creek_lower']:+.1f} cfs (gaining)", f"{m4_sf.get('flat_creek_upper', 0) + m4_sf.get('flat_creek_lower', 0):+.1f} cfs", "FAIL (~2x high)"),
        ("Gros Ventre Fan (13014500 Kelly -> 13015000 Zenith)", "117–168 cfs winter/shoulder seepage LOSS to fan", f"{prod_sf['gros_ventre']:+.1f} cfs (losing)", f"{m4_sf.get('gros_ventre', 0):+.1f} cfs", "CLOSE (-12% to -35%)"),
        ("Snake Valley Net (13018750 - [Moose+GV+Fish+Flat])", "+94 cfs Oct-Mar baseflow / +212 cfs annual med (+130–260 cfs net valley GW)", f"{prod_sf['snake_upper'] + prod_sf['snake_lower']:+.1f} cfs (net gaining)", f"{m4_sf.get('snake_upper', 0) + m4_sf.get('snake_lower', 0):+.1f} cfs", "FAIL (1.7-3.8x high)"),
        ("Total Valley GW Discharge to Rivers", "~150–300 cfs empirical winter baseflow closure", f"{abs(prod_sf['snake_lower'] + prod_sf['fish_creek'] + prod_sf['flat_creek_upper'] + prod_sf['flat_creek_lower'] + prod_sf['hoback']):.1f} cfs", f"{abs(m4_sf.get('snake_lower',0) + m4_sf.get('fish_creek',0) + m4_sf.get('flat_creek_upper',0) + m4_sf.get('flat_creek_lower',0) + m4_sf.get('hoback',0)):.1f} cfs", "FAIL (2.5-4x high)"),
    ]
    river_rows = "".join(
        f"<tr><td><strong>{esc(r[0])}</strong></td><td>{esc(r[1])}</td><td class='num'>{esc(r[2])}</td><td class='num'>{esc(r[3])}</td><td>{badge(r[4], 'fail' if 'FAIL' in r[4] else 'pass')}</td></tr>"
        for r in river_compare
    )

    # Seasonal Swings
    sw = flow.get("seasonal_swing_validation", {})
    sw_rows = "".join(
        f"<tr><td>{esc(s['site_id'])}</td><td>{esc(s['name'])}</td><td>{esc(s['area'])}</td><td class='num'>{s['n_years']}</td><td class='num'>{fmt(s['obs_med_swing_ft'])} ft</td><td class='num'>{fmt(s['mod_med_swing_ft'])} ft</td><td class='num'>{fmt(s['ratio_mod_to_obs'], 3)}&times;</td></tr>"
        for s in (sw.get("sites") or [])[:12]
    )

    # Transport Summary Table
    pf = tr["pfas_holdout"]
    sp = tr["south_park_holdout"]
    fc = tr["fish_creek_holdout"]
    sc = tr["wqp_and_stream_chemistry"]["conservative_sc_mixing_test"]
    tr_rows = [
        ("JAC Airport PFAS (LOO-CV, 4 quant wells)", f"Log10 RMSE {pf['loo_cv_4wells']['metrics']['log10_rmse']} ({pf['loo_cv_4wells']['metrics']['factor_rmse']}x)", "2-anchor holdout (JH-2, JH-1.5D): 1.72x factor; note CT/JH-1/JH-DI1 ND enforced by APRON box geometry", badge("PASS (with caveat)", "warn")),
        ("South Park NO3 Temporal Hindcast (fit <=2014 -> 2019-2024)", f"Blind 2024 Pub Place: {sp['temporal_hindcast_pre2015_to_2019_2024']['post2015_obs_vs_blind_pred'][-1][2]} vs obs 14.8 mg/L", "Unscaled model overpredicts 1995-2014 by +62%..+124%; rescaling to <=2014 underpredicts 2024 by ~2x", badge("FAIL (Slope Mismatch)", "fail")),
        ("South Park NO3 Spatial Leave-PubPlace-Out (n=5)", f"Log10 RMSE {sp['no3_tuning_ablation_fixed50m_vs_reported']['leave_pub_place_predict_others']['metrics']['log10_rmse']} ({sp['no3_tuning_ablation_fixed50m_vs_reported']['leave_pub_place_predict_others']['metrics']['factor_rmse']}x)", "Systematic 0.43x underprediction on O Bar B, Valley View, Old West Cabins, Flat Ck USGS", badge("FAIL (>0.45 Gate)", "fail")),
        ("South Park NH3 WWTP -> Downgradient WGF Holdout", f"Log10 RMSE {sp['nh3_wwtp_to_wgf_holdout']['blind_wgf_holdout']['metrics']['log10_rmse']} ({sp['nh3_wwtp_to_wgf_holdout']['blind_wgf_holdout']['metrics']['factor_rmse']}x)", "WGF #2: 2.69 vs 4.4 mg/L; WGF #3: 0.24 vs 1.7 mg/L (7x low -> nitrification decay k=0.025/d too fast)", badge("FAIL (>0.45 Gate)", "fail")),
        ("Fish Creek N (7 USGS Wells, Fixed 50 m vs 175 m)", f"Log10 RMSE {fc['fixed_50m_metrics']['log10_rmse']} ({fc['fixed_50m_metrics']['factor_rmse']}x)", "Well concentrations stable under fixed 50 m sampling (not a radius-tuning artifact)", badge("PASS (Wells)", "pass")),
        ("Fish Creek Independent Winter Stream N Flux", f"Modeled {fc['independent_stream_n_flux_audit']['modeled_total_load_kg_yr']:.0f} kg/yr vs 1,373–5,528 kg/yr winter obs", "8x–30x inflated by 4.7x excess groundwater discharge into Fish Creek", badge("FAIL (Flow-Driven)", "fail")),
        ("Snake River Conservative Winter Discharge & SC Mixing", f"Model implies {sc['implied_winter_q_snake_blw_flat_cfs']['model_summed_discharge']:.0f} cfs vs {sc['implied_winter_q_snake_blw_flat_cfs']['observed_jan_feb_med']:.0f} cfs obs (+331 cfs excess)", f"SC blw Flat Ck: obs {sc['obs_snake_blw_flat_sc']} vs empirical-flow mix {sc['pred_sc_using_empirical_winter_flows_1240cfs']} uS/cm", badge("FAIL (+331 cfs)", "fail")),
    ]
    tr_html = "".join(
        f"<tr><td><strong>{esc(r[0])}</strong></td><td class='num'>{esc(r[1])}</td><td>{esc(r[2])}</td><td>{r[3]}</td></tr>"
        for r in tr_rows
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Teton Water Model — Sealed Holdout &amp; Process Evaluation Scorecard</title>
<style>
  :root {{
    --paper: #f7f6f2; --surface: #ffffff; --ink: #1d242a; --ink2: #4b545c; --muted: #6c757d;
    --border: #dcd7cc; --river: #2c5d7c; --terra: #a84a28; --moss: #4a6b53; --amber: #9e6b24;
  }}
  body {{ margin:0; background:var(--paper); color:var(--ink); font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  main {{ max-width:1160px; margin:0 auto; padding:24px 18px 64px; }}
  h1 {{ margin:0 0 8px; font-size:26px; letter-spacing:-0.02em; }}
  h2 {{ margin:28px 0 10px; font-size:17px; border-bottom:1px solid var(--border); padding-bottom:5px; }}
  p {{ margin:0 0 12px; color:var(--ink2); max-width:85ch; }}
  .kicker {{ font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:var(--river); margin-bottom:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:16px 0 22px; }}
  .kpi {{ background:var(--surface); border:1px solid var(--border); border-radius:4px; padding:12px 14px; border-top:3px solid var(--river); }}
  .kpi.warn {{ border-top-color:var(--amber); }} .kpi.fail {{ border-top-color:var(--terra); }} .kpi.pass {{ border-top-color:var(--moss); }}
  .kpi-val {{ font-size:20px; font-weight:700; font-variant-numeric:tabular-nums; }}
  .kpi-lbl {{ font-size:11.5px; font-weight:600; color:var(--ink2); margin-top:2px; }}
  .kpi-sub {{ font-size:11px; color:var(--muted); margin-top:2px; }}
  .wrap {{ overflow-x:auto; background:var(--surface); border:1px solid var(--border); border-radius:4px; margin:10px 0 16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.4px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #ece8df; text-align:left; vertical-align:top; }}
  th {{ background:#f2f0ea; font-size:11px; text-transform:uppercase; letter-spacing:0.04em; color:var(--ink2); }}
  .num {{ font-variant-numeric:tabular-nums; white-space:nowrap; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:3px; font-size:10.5px; font-weight:700; white-space:nowrap; }}
  .pill-pass {{ background:#e6f0e8; color:var(--moss); }}
  .pill-warn {{ background:#f6ecd8; color:var(--amber); }}
  .pill-fail {{ background:#f7e5e0; color:var(--terra); }}
  .callout {{ background:var(--surface); border:1px solid var(--border); border-left:4px solid var(--terra); border-radius:4px; padding:12px 15px; margin:14px 0; }}
  .callout h3 {{ margin:0 0 6px; font-size:14px; }}
  .callout ul {{ margin:0; padding-left:18px; font-size:13px; color:var(--ink2); }}
  .callout li {{ margin-bottom:4px; }}
  @media (max-width:860px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
</head>
<body>
<main>
  <div class="kicker">powjh-water-map · Sealed Holdout Vault &amp; Process Audit (Options A + B + C)</div>
  <h1>Model-Building Process Evaluation Scorecard</h1>
  <p>Evaluates the Jackson Hole 3D groundwater flow and transport modeling pipeline under strict 4 km macro-spatial blocks, Leave-One-Sub-Basin-Out (LOSO), temporal splits (&le;2016 &rarr; 2017–2025 heads; &le;2014 &rarr; 2019–2024 Pub Place nitrate), empirical 3-well gradient azimuths, 26 multi-year USGS seasonal swings, and newly pulled USGS river/stream discharge benchmarks.</p>

  <div class="grid">
    <div class="kpi warn">
      <div class="kpi-val">{fmt(models['M0_naive_idw_4km']['usgs_outer_4km']['medae_ft'])} / {fmt(models['M0_naive_idw_4km']['wseo_outer_4km']['medae_ft'])} ft</div>
      <div class="kpi-lbl">M0 Naive IDW Outer 4 km MedAE</div>
      <div class="kpi-sub">Null baseline (USGS / WSEO) that 3D physics must beat</div>
    </div>
    <div class="kpi fail">
      <div class="kpi-val">0.157&times; ({fmt(sw.get('median_mod_swing_ft'))} vs {fmt(sw.get('median_obs_swing_ft'))} ft)</div>
      <div class="kpi-lbl">Seasonal Head Swing Ratio (n={sw.get('n_multiyear_usgs_sites')})</div>
      <div class="kpi-sub">84% amplitude collapse across 26 multi-year USGS wells</div>
    </div>
    <div class="kpi fail">
      <div class="kpi-val">195 vs 41 cfs</div>
      <div class="kpi-lbl">Fish Creek Modeled vs Winter Baseflow</div>
      <div class="kpi-sub">4.7&times; too much GW discharge (drives 8–30&times; N flux excess)</div>
    </div>
    <div class="kpi pass">
      <div class="kpi-val">{fmt(m4_sf.get('fish_creek'), 0)} cfs (M4 Fix)</div>
      <div class="kpi-lbl">M4 River-Bounded Process Experiment</div>
      <div class="kpi-sub">Adding empirical USGS river bounds without hurting heads</div>
    </div>
  </div>

  <h2>1. Flow &amp; Gradient Ablation Ladder (M0 &rarr; M1 &rarr; M2 &rarr; M3 &rarr; M4)</h2>
  <p>Outer 4 km Vault: <strong>23 USGS + 644 WSEO wells</strong> strictly sealed from inner training and checkpointing. Gradient error uses empirical 3-well triangulation planes (138 USGS all / 18 outer 4 km).</p>
  <div class="wrap">
    <table>
      <thead>
        <tr>
          <th>Model / Process Stage</th>
          <th>Outer 4 km USGS MedAE / RMSE (ft)</th>
          <th>Outer 4 km WSEO MedAE / RMSE (ft)</th>
          <th>Post-2016 WSEO MedAE (ft)</th>
          <th>Overfit Ratio (Out/Tr)</th>
          <th>3-Well Flow Angle Err All (Outer)</th>
          <th>JAC Grad (Target 0.0068)</th>
          <th>RIV Flux: Fish / Flat / Lower Snake (cfs)</th>
        </tr>
      </thead>
      <tbody>{"".join(flow_rows)}</tbody>
    </table>
  </div>

  <h2>2. Leave-One-Sub-Basin-Out (True Spatial Extrapolation)</h2>
  <p>100% of wells inside the target sub-basin removed from both training and inner validation (starting from uncalibrated M1 prior).</p>
  <div class="wrap">
    <table>
      <thead>
        <tr><th>Held-Out Sub-Basin</th><th>Model</th><th>Held-Out USGS</th><th>Held-Out WSEO</th><th>Held-Out Flow Angle Err</th></tr>
      </thead>
      <tbody>{"".join(loso_rows)}</tbody>
    </table>
  </div>

  <h2>3. Independent USGS River &amp; Stream Baseflow Mass-Balance Audit</h2>
  <p>Computed from newly fetched + cached USGS NWIS daily gauges (1979–2026) and 1,150 USGS OGC synoptic field discharge measurements (never used in flow calibration).</p>
  <div class="wrap">
    <table>
      <thead>
        <tr><th>River / Creek Reach</th><th>Empirical USGS Baseflow / Paired-Gauge Truth</th><th>Current Production Model</th><th>M4 River-Bounded Experiment</th><th>Verdict</th></tr>
      </thead>
      <tbody>{river_rows}</tbody>
    </table>
  </div>

  <h2>4. Transport Holdouts, Temporal Hindcasts &amp; Stream-Chemistry Audit (Option B)</h2>
  <div class="wrap">
    <table>
      <thead>
        <tr><th>Test / Corridor</th><th>Blind Holdout Result</th><th>Diagnosis</th><th>Status</th></tr>
      </thead>
      <tbody>{tr_html}</tbody>
    </table>
  </div>

  <h2>5. Seasonal Transient Head Swing Audit (Top 12 of {sw.get('n_multiyear_usgs_sites')} Multi-Year USGS Wells)</h2>
  <div class="wrap">
    <table>
      <thead>
        <tr><th>USGS Site</th><th>Name</th><th>Area</th><th>Years</th><th>Obs Med Swing</th><th>Modeled Swing</th><th>Ratio</th></tr>
      </thead>
      <tbody>{sw_rows}</tbody>
    </table>
  </div>

  <div class="callout">
    <h3>Adversarial Leakage &amp; Process Findings (Hydrogeology Validation Architect Audit)</h3>
    <ul>
      <li><strong>Hidden Structural Leakage (<code>wt_prior_m</code>):</strong> <code>build_hydro_3d.py</code> fits a thin-plate spline to 100% of all 3,623 wells, which <code>build_mf6_grid.py</code> then uses to set <code>botm[0..4]</code> layer thickness and <code>ghb_north/ghb_south</code> boundary heads before any CV split exists.</li>
      <li><strong>Stage-1 Leakage &amp; Hardcoded Targets:</strong> <code>build_mf6_gwf.py</code> fits all 23 parameters on 100% of wells, and both Stage 1 &amp; Stage 2 explicitly optimize Wright (2013) JAC gradient/velocity and one-sided RIV sign bounds (with zero upper bound on creek drainage).</li>
      <li><strong>Sub-Model Over-Parameterization:</strong> Per-well tuned sampling radii (<code>48–150 m</code>), <code>APRON</code> geometry exclusion boxes (PFAS), 10-day auto-rescaling to lock <code>360 ppb</code> (Benzene), and proximity multipliers (<code>np_w=4.2</code>, Hoback) inflate in-sample appearance while masking transport errors (South Park temporal slope + WGFD NH<sub>3</sub> decay).</li>
    </ul>
  </div>
</main>
</body>
</html>
"""
    out = RUN_DIR / "index.html"
    out.write_text(page, encoding="utf-8")
    print("Wrote HTML scorecard ->", out)


if __name__ == "__main__":
    main()
