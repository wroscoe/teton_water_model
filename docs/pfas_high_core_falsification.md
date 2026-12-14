# Airport PFAS High-Core Falsification Audit (M7 / `a7c1c67`)

**Question:** If certified well tests inside our modeled Jackson Hole Airport (JAC) PFAS high-core area (`≥40 ppt`) come back **zero (non-detect)**, what are the first three assumptions we would revise in our model?

**Audited Code & Data:** `scripts/run_gpu_pfas_3d.py`, `scripts/build_mf6_grid.py`, `scripts/build_mf6_gwf.py`, `data/gpu_pfas_3d.json`, `data/wells_3d.json`, and M7 3D fields (`gpu_pfas_3d.npz`, `grid_3d.npz`, `gpu_flow_233sp.npz`, `gpu_calibration.json`).

---

## Baseline Vulnerability in M7 (`a7c1c67`)

1. **99.9% of the modeled `≥40 ppt` core is trapped in shallow Layer 1:** In `2026_Q4`, `1,338` of `1,339` cells `≥40 ppt` (`3.345 km²`) are in **L1**, vs. only `0.018 km²` in L2 and `0.005 km²` in L3. Across the `0.5–3.5 mi` residential corridor (`n = 398` WSEO wells), L1 reaches `117.25 ppt` (`35` wells `≥40 ppt`, vs. Trihydro's Sep 2025 `10/15` homes `4–43 ppt`), whereas **L2 never reaches 40 ppt** (`max 33.1 ppt`; DOM median `3.4 ppt` in `2026_Q4`).
2. **44% of the high core sits at or west of the Snake River:** `587` of `1,338` L1 cells `≥40 ppt` (`1.468 km²`) cross or sit west of the Snake River — including `1.300 km²` beyond `5 mi`, `99.1 ppt` near the West Bank confluence (`43.5582, -110.7979`), `75.3 ppt` in Zone 8 (`Spring Creek / West Bank`), and a `260.1 ppt` hotspot `12.5 mi` south in South Park (`Zone 4`).
3. **Narrow, single-anchor upstream ribbon:** From `0.2–3.5 mi`, the `≥40 ppt` core is only **`113–357 m` wide** and is extrapolated from **`8` impacted JAC fence wells** within `~150–400 m` of the airport, with zero mid-plume concentration targets.

---

## Top 3 Assumptions We Would Change First

### 1. Shallow Layer-1 Bottleneck & Vertical Separation (`k7_l1_mult = 0.08`, weak vertical mixing, & shallow screen bias)

- **Current assumption:** `build_mf6_gwf.py` (`L509–516`) throttles Zone 7 (`JAC Pinedale Outwash`, `k7 = 780 m/d`) in Layer 1 (`top 85.3 ft`, `DTW ~44–54 ft`) by `k7_l1_mult = 0.08`, creating a **~13× velocity cliff** between L1 (`Kh = 68.5 m/d`, `v = 3.1–4.3 ft/d`) and L2 (`Kh = 893.6 m/d`, `v = 39.1 ft/d`). Transport drops particles near the top of the water table (`z_enter = hit_wt - [0..14 m]`), uses tiny vertical dispersivity (`alpha_TV = 0.01 * alpha_L` = `0.03–0.3 m`) with `kh_kv = 9.0`, anchors `M_part = 7,048.68 µg/particle` (`14.1 kg` PFOS) mostly on shallow L1 fence wells (`4.3/5.8` weight), and weights domestic wells over the bottom `15 ft` of `total_depth_ft` (`84–98%` L1 weight).
- **Why this yields real-world zeros:**
  1. **Deep casing / aquitard separation:** Domestic wells cased/grouted past `~70–85 ft` (or beneath a local silt/till lens) tap clean regional L2/L3 cobble water beneath a thin shallow plume.
  2. **Artificial L1 stall & over-calibrated mass:** Wright (2013, USGS SIR 2013-5184) measured `K = 1,200–2,900 ft/d` (`32–40 ft/d`) at `55–102 ft` depth (inside L1). Slowing L1 to `3–4 ft/d` artificially strands `40–82 ppt` near Golf & Tennis years after the Oct 2023 F3 foam switch; at real `35–40 ft/d` speeds, episodic releases flush rapidly while most airport PFOS stays sequestered in the `44–55 ft` vadose/air–water-interface (AWI) zone (`AWI_FRAC >> 12%`) rather than migrating continuously at `14.1 kg`.
- **Revision:** Test raising `k7_l1_mult` (`0.08 → 0.4–1.0`) with episodic pre-2022 AFFF pulses and higher vadose/AWI retention, and replace the `td - 15 ft` heuristic with actual driller sanitary-seal/screen-top intervals.

### 2. Missing River Capture on `snake_upper` (`gid = 1`) & `spring_creek` (`gid = 8`) — *Confirmed Code Bug*

- **Current assumption:** In `scripts/run_gpu_pfas_3d.py` (`L768–778`), strong gaining-reach river capture is restricted to:
  ```python
  is_gaining_reach = (rg_p == 2) | (rg_p == 4) | (rg_p == 5) | (rg_p == 6)
  ```
  This **omits `rg_p == 1` (`snake_upper`) and M7's new `rg_p == 8` (`spring_creek`)**, even though M7's flow field has **`84` strongly gaining `snake_upper` cells (`−63.2 cfs`)** right across the plume crossing (`lat 43.570–43.530`, up to `−5.66 cfs/row`) and `spring_creek` gains **`−29.5 cfs`**. Under `~is_gaining_reach`, capture is throttled to `0.25×` in only the top `3 m` of L1.
- **Why this yields real-world zeros:** Between `M6b` (`edfe270`) and `M7` (`a7c1c67`), omitting `gid = 1` and `gid = 8` cut `2036_Q4` `snake_upper` capture from `27.93%` to `10.81%` (`total river capture 69.95% → 51.75%`), letting `44%` of the `≥40 ppt` core tunnel under the Snake River onto the West Bank and down to South Park. If the real gaining Snake River / Gros Ventre / Spring Creek discharge zone acts as a hydraulic divide (consistent with Teton County's observed corridor stopping at the confluence), **wells west or south of the river (`≥3.5 mi`) will read `0 ppt`**.
- **Revision:** Add `(rg_p == 1) | (rg_p == 8)` wherever `qr_p < 0` in `is_gaining_reach`, calibrate streambed vertical capture against paired Snake River seepage runs (`2.5–5.5 mi`), and verify shallow L1 river-interaction thickness.

### 3. Unconstrained Plume Trajectory (`226°` IFT Azimuth) & Over-Broad Uniform Source Apron (`690 × 345 m`)

- **Current assumption:** A uniform `690 × 345 m` apron (`APRON_LAT 43.6008..43.6070`, `APRON_LON -110.7398..-110.7355`, continuous `1979–2023.75`) on a smooth `100 m` Tikhonov-regularized K field (`226.0°` at JAC, curving `230° → 219°`), with **zero mid-plume concentration targets** and **~8× damped seasonal head swings** (`0.88–1.01 ft` modeled vs. `7.55–8.78 ft` observed at `JH-1..JH-4`, omitting seasonal flood-pulse flow rotation).
- **Why this yields real-world zeros:** Our modeled `≥40 ppt` core is only `113–357 m` wide. In braided Pinedale outwash, cobble paleochannels and discrete `50–150 m` ARFF training/calibration pads can shift a narrow plume **`5–12°` more west (`235–248°` directly into the upper Snake River in `1.5–2.2 mi`)** or **`5–12°` more south (`205–218°` along East GV Butte / Spring Gulch)** — leaving wells inside our painted corridor completely clean.
- **Revision:** Replace the uniform `690 m` box with discrete ARFF/training-pad footprints and run a `±10°` directional / paleochannel ensemble conditioned on off-airport detections and non-detections.

*(Corollary: If shallow L1 wells directly along the Golf & Tennis centerline near the airport all return `0 ppt`, strong airport vadose/AWI sequestration (`AWI_FRAC >> 12%`) and episodic pre-2010 releases are retaining PFOS near `JH-3/JH-1.5R` rather than sustaining a `14.1 kg` plume.)*

---

## Diagnostic Decision Matrix for Zero-Detect Well Tests

| Data to Collect From Zero-Detect Wells | Points to **#1 (Vertical L1 Trap / Casing)** | Points to **#2 (River Capture Divide)** | Points to **#3 (Azimuth / Paleochannel Miss)** |
| --- | --- | --- | --- |
| **Casing / sanitary-seal & screen depth vs. driller log** | Cased past `~70–85 ft` (tapping L2/L3 cobbles) or logged silt/clay/till lens above screen; or shallow `<65 ft` L1 wells show high `K` & young (`<3 yr`) clean water. | Shallow `<60 ft` wells **west/south of the Snake** (West Bank / Confluence / Spring Creek) are all ND while shallow **east-bank** `<2.5 mi` wells have hits. | Unsealed shallow `50–75 ft` L1 wells directly inside our east-bank `>40 ppt` stripe are ND, while side wells (`300–800 m` WNW or SSE) show detections. |
| **Parcel coordinates & static water-level (`SWL`) gradient** | Paired shallow (`55–65 ft`) vs. deep (`90–130 ft`) wells on the same lot show vertical head drop or sharp concentration cliff (`JH-3` vs `JH-3DR`). | `SWL` west/south of the Snake slopes **toward** the Snake River / Spring Creek (gaining divide) rather than continuing SW. | 3-point water-level contours across Golf & Tennis / Bar BC point `235–248°` (toward Snake) or `205–218°` (toward GV / Spring Gulch) instead of `226–230°`. |
| **Co-analytes & tracers** (`PFHxS`, `PFOA`, `PFPeA/PFHxA`, `6:2 FTS`; `Cl⁻`, `NO₃⁻`, `SC`; `³H`, `δ¹⁸O/δ²H`, `DO`) | High `³H` + snowmelt `δ¹⁸O` + low `Cl⁻/NO₃⁻` in deep L2/L3 wells shows clean regional recharge undercutting shallow terrace water. | West-bank wells carry a river-recharged / Fish Creek `δ¹⁸O`, `DO`, and specific conductance signature distinct from east-bank terrace water. | **All** PFAS chains are ND even with local septic `Cl⁻/NO₃⁻/B` (flowpath missed parcel); if short-chain `PFPeA/PFHxA` or `PFHxS` appear *without* `PFOS`, strong `PFOS` retardation/AWI (`R >> 1.4`) is holding PFOS back near JAC. |
