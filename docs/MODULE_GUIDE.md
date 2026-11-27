# Module guide (simple English)

In commands below, `python` means the Python inside `.venv` (activate it first).
Run the steps in this order; each uses the output of the one before.

## 1. Downloader — `src/data_collection/downloader.py`
- **Purpose:** collect forecasts and ERA5 data.
- **Method:** HTTP requests in 91-day chunks; retries with growing waits; rate limiting; cache.
- **Input → output:** `config/config.yaml` → `data/raw/**.json.gz`.
- **Connects to:** preprocessing.
- **Run:** `python -m src.data_collection.downloader --check`, then without `--check`.
- **Expected:** lines like `[12/660] ECMWF | Mumbai | ...`, ending `Download complete.` A long wait message is normal.
- **Errors:** *Connection error* → check internet and rerun. *STOPPED daily limit* → rerun tomorrow. *Request rejected* → a model or variable is unavailable; keep the message.

## 2. Preprocessing — `src/preprocessing/preprocess.py`
- **Purpose:** clean data and make one row per place, day, lead and model.
- **Method:** unit check, range check, duplicate removal, missing analysis, daily aggregation, IQR outlier report.
- **Input → output:** raw files → `forecasts.csv`, `reference_weather.csv`, `merged_weather_data.csv`, `model_skill_data.csv`.
- **Run:** `python -m src.preprocessing.preprocess`
- **Expected:** row counts and `Common cases kept: X of Y`.
- **Errors:** *No raw files* → download first. *No common records* → a model has a missing variable; open `reports/tables/missing_values_hourly.csv`. *Unexpected unit* → keep the default units.

## 3. Features — `src/feature_engineering/features.py`
- **Purpose:** describe the weather situation using forecasts only.
- **Method:** model mean and spread, anomalies, log rain, cyclic season; drop highly correlated features; impute, clip, standardise.
- **Input → output:** `forecasts.csv` → `clustering_features.csv`, `models/feature_builder.joblib`.
- **Run:** `python -m src.feature_engineering.features`
- **Expected:** list of features used.
- **Errors:** *period has no data* → fix dates in the config.

## 4. Clustering — `src/clustering/`
- **Purpose:** discover situation types (the core of INT396).
- **Method:** K-Means, Ward agglomerative, DBSCAN, Gaussian Mixture; four quality measures; stability.
- **Input → output:** features → `cluster_model.joblib`, `cluster_info.json`, `cluster_assignments.csv`, comparison tables.
- **Run:** `python -m src.clustering.train`
- **Expected:** one line per candidate, then `SELECTED: ...`. Takes about 5-20 minutes depending on the laptop (DBSCAN is the slowest).
- **Errors:** *Model files not found* → run step 3. *MemoryError* → lower `agglomerative_sample`.

## 5. Behaviour analysis — `src/evaluation/behaviour.py`
- **Purpose:** show how each model performs in each cluster.
- **Method:** MAE, RMSE, bias, correlation, rain POD/FAR/CSI, skill separation, block permutation, block bootstrap.
- **Input → output:** clusters + errors → profile, skill, separation and ranking tables; cluster names.
- **Run:** `python -m src.evaluation.behaviour`
- **Errors:** usually an earlier step was changed → rerun from clustering.

## 6. Blending — `src/blending/blend.py`
- **Purpose:** combine models, globally and per cluster.
- **Method:** inverse-error weights; shrinkage; validation tuning; test evaluation.
- **Input → output:** merged data + clusters → `blend_weights.json` and blend tables.
- **Run:** `python -m src.blending.blend`
- **Expected:** weights printed for each variable.

## 7. Summary, figures, report, slides
- `python -m src.evaluation.summary` → the *Metric | Result | Interpretation* table.
- `python -m src.visualization.figures` → PNG files in `reports/figures`.
- `python -m src.reporting.report` → Word report.
- `python -m src.reporting.slides` → 12-slide presentation.
- **Common error:** *Permission denied* → close the Word/PowerPoint file and rerun.

## 8. Prediction — `src/inference.py`
- **Purpose:** identify the situation of one forecast case and blend it.
- **Run:** `python -m src.inference --location "Mumbai" --date 2026-07-15 --lead 1`
- **Expected:** situation name and a table of model and blended values.
- **Errors:** *No forecasts for that ...* → choose a date inside the period; check spelling.

## 9. Dashboard — `app.py`, `dashboard/`
- **Purpose:** present results. It never retrains.
- **Run:** `streamlit run app.py`
- **Errors:** see the troubleshooting table in `SETUP_WINDOWS.md`.
