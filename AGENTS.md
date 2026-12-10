# explore_teton_water — Agent Guide

- **Runtime:** `server.py` uses Python 3.12 stdlib only. Frontend is plain HTML, CSS, native ES modules (`static/*.js`), and vendored Leaflet (`static/vendor/leaflet.*`)—no bundler or npm build step.
- **Data & media:** Normalized app datasets in `data/` and the Home card thumbnails `static/media/card_*.png` are tracked in git and deployed by GitHub Pages (built reproducibly via `scripts/`). Rendered story animations and the flow-vector gallery live outside the repo in `/hd2/data/powjh-water-map/media` (gitignored; render scripts write there). Keep large raw downloads, shapefiles, and 3D flow `.npz` archives in an external cache directory outside the repo.
- **Privacy:** WSEO well owner PII (`FirstName`, `LastName`, `Company`, `CreatedBy`, `FacilityName`) and residential homeowner names must never be requested or written into exported `data/` files.
- **Network binding:** Never bind `0.0.0.0` or `::`. Default bind is `127.0.0.1` on port `8140` (pass explicit IPs via `--bind` or `POWJH_BIND`).
- **Design aesthetic:** Tufte-inspired warm-paper editorial palette (paper `#f7f6f2`, river `#2c5d7c`, terracotta `#a84a28`, moss `#4a6b53`, amber `#9e6b24`), tabular numerals, no emojis, primary-source citations on every feature.
- **Tests:** Run smoke and model tests with:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s tests -p "*_test.py" -v
  node --test tests/flow_model_node_test.mjs
  node --test tests/ecoli_model_node_test.mjs
  ```
- See `GOTCHAS.md` for upstream API quirks before modifying any fetch script.
