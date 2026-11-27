"""Fixed text and result-driven findings shared by the report and the slides."""
import pandas as pd

from src import config
from src.utils import VARIABLE_INFO, load_json, read_table

TITLE = "Forecast Behaviour Grouping for Multi-Model Blending"
STUDENT = [("Student", "Syed Afzan Farsi"), ("Registration number", "12404167"), ("Group", "G31"),
           ("Course", "INT396 – Unsupervised Learning"), ("SIH Problem ID", "SIH26081"),
           ("Original problem statement", "Hybrid AI–NWP Multi-Model Forecast Blending System"),
           ("Organisation", "Ministry of Earth Sciences (MoES)"),
           ("Department", "National Centre for Medium Range Weather Forecasting (NCMRWF)"),
           ("Theme", "Disaster Management"), ("Category", "Software")]
PROBLEM = ("Forecasting systems perform differently depending on region, season, lead time and weather "
           "situation. Combining them with one set of fixed weights ignores this. The task is to discover "
           "weather situation groups in which forecasting models behave differently, and to use that "
           "knowledge to support adaptive blending.")
OBJECTIVES = [
    "Discover weather situation types using unsupervised clustering.",
    "Identify how different forecasting models behave in each cluster.",
    "Produce situation clusters and test whether model skill differs meaningfully between them.",
    "Report Silhouette Score, between-cluster skill separation and clustering stability.",
    "Implement a baseline global blend with fixed model weights.",
    "Provide a forecaster dashboard of situation groups and model performance.",
    "Compare global blending with cluster-conditioned blending (optional extension).",
]
LIMITATIONS = [
    "The reference is ERA5 reanalysis, not independent station observations. ERA5 is produced with an ECMWF "
    "model system, which may favour the ECMWF forecast in comparisons.",
    "ERA5 has a grid of about 25 km, so local extremes, especially intense rainfall, are smoothed.",
    "The study covers selected Indian cities, not the whole country or the ocean.",
    "The archive is short. There is one training year and one test year, so unusual years are not represented.",
    "Operational models are upgraded from time to time, so their behaviour can change within the period.",
    "Daily aggregates hide sub-daily timing errors.",
    "Open-Meteo interpolates and downscales model output to each point; results are not raw model-grid scores.",
    "GFS and ICON are requested as Open-Meteo 'seamless' products, which may combine model resolutions.",
    "No genuine AI weather model is included in the default configuration.",
    "Locations share weather systems, so samples are not independent; weekly block resampling reduces but "
    "does not remove this problem.",
]
FUTURE = [
    "Verify against IMD station or gridded rainfall observations.",
    "Add AI forecast models (for example ECMWF AIFS) once a long enough common archive exists.",
    "Add more years, grid points and upper-air circulation features.",
    "Learn weights per lead day and per region as well as per situation.",
    "Evaluate probabilistic blends and extreme-event warnings.",
]
REFERENCES = [
    "Bauer, P., Thorpe, A., & Brunet, G. (2015). The quiet revolution of numerical weather prediction. Nature, 525, 47–55.",
    "Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., & Tian, Q. (2023). Accurate medium-range global weather forecasting with 3D neural networks. Nature, 619, 533–538.",
    "Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis. Communications in Statistics, 3(1), 1–27.",
    "Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1(2), 224–227.",
    "Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. Proceedings of KDD-96, 226–231.",
    "Ferranti, L., Corti, S., & Janousek, M. (2015). Flow-dependent verification of the ECMWF ensemble over the Euro-Atlantic sector. Quarterly Journal of the Royal Meteorological Society, 141, 916–924.",
    "Hersbach, H., Bell, B., Berrisford, P., et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146, 1999–2049.",
    "Hersbach, H., Bell, B., Berrisford, P., et al. (2023). ERA5 hourly data on single levels from 1940 to present [Data set]. https://doi.org/10.24381/cds.adbb2d47",
    "Hubert, L., & Arabie, P. (1985). Comparing partitions. Journal of Classification, 2, 193–218.",
    "Krishnamurti, T. N., Kishtawal, C. M., LaRow, T. E., et al. (1999). Improved weather and seasonal climate forecasts from multimodel superensemble. Science, 285, 1548–1550.",
    "Lam, R., Sanchez-Gonzalez, A., Willson, M., et al. (2023). Learning skillful medium-range global weather forecasting. Science, 382, 1416–1421.",
    "Michelangeli, P.-A., Vautard, R., & Legras, B. (1995). Weather regimes: recurrence and quasi stationarity. Journal of the Atmospheric Sciences, 52, 1237–1256.",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Raftery, A. E., Gneiting, T., Balabdaoui, F., & Polakowski, M. (2005). Using Bayesian model averaging to calibrate forecast ensembles. Monthly Weather Review, 133, 1155–1174.",
    "Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65.",
    "Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. Journal of the American Statistical Association, 58, 236–244.",
    "Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.7970649",
    "Open-Meteo documentation: Previous Runs API, https://open-meteo.com/en/docs/previous-runs-api ; Historical Weather API, https://open-meteo.com/en/docs/historical-weather-api ; Licence (CC BY 4.0), https://open-meteo.com/en/licence",
]


def is_synthetic() -> bool:
    return load_json(config.processed_dir() / "data_summary.json")["data_source"] != "open-meteo"


def findings() -> dict:
    """Plain-language statements computed from the result tables."""
    info = load_json(config.models_dir() / "cluster_info.json")
    summary = load_json(config.processed_dir() / "data_summary.json")
    metrics = read_table("blend_metrics_test")
    comparison = read_table("blend_comparison_test")
    separation = read_table("skill_separation")
    best = read_table("best_model_by_cluster")

    models = summary["models"]
    singles = metrics[metrics["method"].isin(models)]
    winners = singles.loc[singles.groupby("variable", sort=False)["mae"].idxmin()]
    overall = [f"{VARIABLE_INFO[r.variable][0]}: {r.method} has the lowest test MAE "
               f"({r.mae:.3f} {VARIABLE_INFO[r.variable][1]})." for r in winners.itertuples()]

    test_best = best[(best["split"] == "test") & (best["cluster"] >= 0)]
    changing = []
    for variable, group in test_best.groupby("variable", sort=False):
        clear = group[group["clear_winner"]]
        if clear["best_model"].nunique() > 1:
            changing.append(f"{VARIABLE_INFO[variable][0]}: different models are clearly best in different clusters ("
                            + "; ".join(f"cluster {r.cluster}: {r.best_model}" for r in clear.itertuples()) + ").")
    if not changing:
        changing = ["No variable had two different clear winners across clusters on the test data."]

    significant = separation[(separation["split"] == "test") & separation["significant_5pct"]]
    total = int((separation["split"] == "test").sum())
    separation_text = (f"{len(significant)} of {total} variables show between-cluster skill separation that is "
                       "significant at 5% after Holm correction on the test period.")

    pair = comparison[(comparison["method"] == "Adaptive blend") & (comparison["compared_with"] == "Global blend")]
    adaptive = [f"{VARIABLE_INFO[r.variable][0]}: MAE change {r.improvement_percent:+.2f}% improvement "
                f"({r.verdict})." for r in pair.itertuples()]
    better = int((pair["verdict"] == "significantly better").sum())
    worse = int((pair["verdict"] == "significantly worse").sum())
    if better > worse:
        verdict = (f"Adaptive blending was significantly better than global blending for {better} of {len(pair)} "
                   f"variables and significantly worse for {worse}.")
    elif worse > better:
        verdict = (f"Adaptive blending did not beat the baseline overall: significantly worse for {worse} and "
                   f"better for {better} of {len(pair)} variables.")
    else:
        verdict = (f"Adaptive blending showed no overall advantage: significantly better for {better} and worse "
                   f"for {worse} of {len(pair)} variables.")

    weights = read_table("blend_weights")
    spread = (weights[weights["method"] == "adaptive"].groupby(["variable", "model"])["weight"]
              .agg(lambda w: w.max() - w.min()))
    reasons = [f"The largest difference between cluster weights for any model and variable is {spread.max():.3f}. "
               + ("Small differences mean the adaptive blend stays close to the global blend."
                  if spread.max() < 0.15 else "The weights therefore do change with the weather situation.")]
    if better < len(pair):
        reasons.append("Possible reasons for limited gains: model ranking that is similar in all clusters; "
                       "error patterns in the test year that differ from earlier years; overlapping clusters; "
                       "and inverse-error weights, which react only mildly to modest skill differences.")
    global_vs_single = comparison[(comparison["method"] == "Global blend")
                                  & comparison["compared_with"].isin(models)]
    global_text = (f"The global blend was significantly better than the best single model (chosen before testing) for "
                   f"{int((global_vs_single['verdict'] == 'significantly better').sum())} of {len(global_vs_single)} "
                   f"variables and significantly worse for "
                   f"{int((global_vs_single['verdict'] == 'significantly worse').sum())}.")
    return {"info": info, "summary": summary, "overall": overall, "changing": changing,
            "separation": separation_text, "adaptive": adaptive, "verdict": verdict, "reasons": reasons,
            "global": global_text}
