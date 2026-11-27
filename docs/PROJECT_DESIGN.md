# Project planning and design

## 1. Problem analysis
Question: *are there weather situations in which forecast models behave differently, and does
using that knowledge improve a blend?* The answer may be "yes", "partly" or "no". The project
is built to measure it honestly.

## 2. Architecture
```
Previous Runs API (ECMWF, GFS, ICON; lead 1-3 days)     Archive API (ERA5)
                 \                                          /
                  raw JSON -> checks -> daily common sample
                  |                                  |
     forecast-only features                   forecast - ERA5 errors
                  |                                  |
            clustering ------------------> skill per cluster
                  |                                  |
                  +------> global and adaptive blends
                                   |
              test-period tables -> dashboard, report, slides
```

## 3. Data source decisions (documentation checked in November 2026)
| Decision | Reason |
|---|---|
| Forecasts from the **Previous Runs API** | Gives true lead time (`_previous_day1..3`). The Historical Forecast API stitches the first hours of successive runs, so it cannot support lead-time verification. |
| Period 2024-04-01 to 2026-09-30 | Documentation says most previous-run archives start in January 2024 and ECMWF IFS 0.25° in February 2024. |
| ECMWF `ecmwf_ifs025`, GFS `gfs_seamless`, ICON `icon_seamless` | Three independent global modelling centres. Availability of every variable must be confirmed with `downloader --check`. |
| Reference `era5` | Consistent, complete, 0.25°, about 5 days delay. A reanalysis, not observations. |
| 15 cities, 3 per region | Covers mountain, desert, coast, plains and north-east rainfall regimes within free API limits. |

## 4. Time split
| Period | Dates | Used for |
|---|---|---|
| Train | 2024-04-01 to 2025-03-31 | climatology, scaler, feature selection, clustering |
| Validation | 2025-04-01 to 2025-09-30 | choose blend power and shrinkage |
| Test | 2025-10-01 to 2026-09-30 | final evaluation only (a full year) |

Final blend weights are learnt on train + validation.

## 5. Preventing leakage
- Clustering inputs come only from forecasts.
- Scaler, clipping limits, climatology and clusters use training data only.
- Clustering selection uses no forecast error.
- Blend settings use validation data; the test period changes no weight (an automated test proves it).
- The "best single model" used for comparison is chosen before the test period.

## 6. Sample unit
One case = (location, date, lead day), using daily values in Indian time. Cases are not
independent, so uncertainty uses whole weeks as blocks.

## 7. Phases
Planning → data → preprocessing → exploration → clustering → evaluation/stability →
behaviour → global blend → adaptive blend → dashboard → tests → report → slides/viva.
Each phase corresponds to a step in `run_pipeline.py` or a document in `docs/`.

## 8. Note on requirements
This design follows the written project brief. Compare it with your professor's PDF before
submission, in case the PDF has extra formatting or content rules.
