# Forecast Behaviour Grouping for Multi-Model Blending

**INT396 Unsupervised Learning · SIH26081 · Group G31**
Syed Afzan Farsi (12404167)

Discovers weather situation groups with clustering, measures how ECMWF, GFS and ICON
behave in each group, and compares a fixed global blend with a cluster-conditioned blend.
Dashboard: **Forecast Behaviour Analytics** (Streamlit).

> **Status of results:** this repository ships code, not results. Run `python run_pipeline.py`
> to download real data and generate datasets, models, tables, figures, the report and slides.

## Quick start (Windows PowerShell, Python 3.11 or 3.12)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m src.data_collection.downloader --check
.\.venv\Scripts\python.exe run_pipeline.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Dashboard address: http://localhost:8501

## Guides

| File | Content |
|---|---|
| [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md) | Step-by-step VS Code setup and troubleshooting |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | GitHub and Streamlit Community Cloud |
| [docs/PROJECT_DESIGN.md](docs/PROJECT_DESIGN.md) | Architecture, data design, method decisions |
| [docs/MODULE_GUIDE.md](docs/MODULE_GUIDE.md) | Each module explained in simple English |
| [docs/VIVA_QUESTIONS.md](docs/VIVA_QUESTIONS.md) | Viva questions and answers |
| [docs/DEMO_AND_CHECKLIST.md](docs/DEMO_AND_CHECKLIST.md) | Professor demonstration and final checklist |

## Folders

```
app.py            dashboard entry point
run_pipeline.py   runs every step in order
config/           settings (dates, locations, models, thresholds)
src/              data_collection, preprocessing, feature_engineering, clustering,
                  evaluation, blending, visualization, reporting, inference.py
dashboard/        dashboard pages
notebooks/        four notebooks that explore the saved results
tests/            automated tests (use synthetic data, no internet)
data/             raw (not uploaded to GitHub), processed, external (provenance)
models/           saved pipeline, clustering model, blend weights
reports/          tables, figures, screenshots, report (.docx), slides (.pptx)
```

## Data and licence

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the data are aggregated to daily
values by this project. Reference: ERA5 reanalysis (Hersbach et al., 2020), which is not
independent ground-truth observation. The free Open-Meteo API is for non-commercial use.
