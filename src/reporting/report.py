"""STEP 9 - Build the academic report (Word) from the actual results.

Output: reports/INT396_Project_Report.docx
Command: python -m src.reporting.report
"""
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src import config
from src.reporting import content as C
from src.utils import VARIABLE_INFO, get_logger, load_json, read_table


class Report:
    def __init__(self):
        self.doc = Document()
        style = self.doc.styles["Normal"]
        style.font.name, style.font.size = "Calibri", Pt(11)
        for section in self.doc.sections:
            section.left_margin = section.right_margin = Inches(1)
        self.tables = self.figures = 0
        footer = self.doc.sections[0].footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)

    def h(self, text, level=1):
        self.doc.add_heading(text, level)

    def p(self, text, italic=False):
        paragraph = self.doc.add_paragraph()
        paragraph.add_run(text).italic = italic
        return paragraph

    def bullets(self, items, style="List Bullet"):
        for item in items:
            self.doc.add_paragraph(item, style=style)

    def table(self, frame, caption, digits=3):
        self.tables += 1
        self.p(f"Table {self.tables}. {caption}", italic=True).paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(frame.columns))
        table.style = "Light Grid Accent 1"
        for cell, name in zip(table.rows[0].cells, frame.columns):
            cell.text = str(name)
        header = table.rows[0]._tr.get_or_add_trPr()
        repeat = OxmlElement("w:tblHeader")
        header.append(repeat)
        for values in frame.itertuples(index=False):
            for cell, value in zip(table.add_row().cells, values):
                if isinstance(value, float):
                    cell.text = "–" if pd.isna(value) else f"{value:.{digits}f}"
                else:
                    cell.text = str(value)
        size = Pt(8 if len(frame.columns) > 5 else 9)
        for row in table.rows:
            for cell in row.cells:
                for run in cell.paragraphs[0].runs:
                    run.font.size = size
        self.doc.add_paragraph()

    def figure(self, name, caption, width=6.3, folder=None):
        path = (folder or config.figures_dir()) / f"{name}.png"
        if not path.exists():
            return
        self.figures += 1
        self.doc.add_picture(str(path), width=Inches(width))
        self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        self.p(f"Figure {self.figures}. {caption}", italic=True)


def build():
    f = C.findings()
    info, summary = f["info"], f["summary"]
    cfg = config.load_config()
    names = load_json(config.models_dir() / "cluster_labels.json")
    r = Report()

    # 1. Title page
    for _ in range(3):
        r.p("")
    title = r.doc.add_heading(C.TITLE, 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r.p("INT396 Unsupervised Learning – Academic Project Report").alignment = WD_ALIGN_PARAGRAPH.CENTER
    r.table(pd.DataFrame(C.STUDENT, columns=["Item", "Detail"]), "Project details")
    if C.is_synthetic():
        warning = r.p("WARNING: GENERATED FROM SYNTHETIC TEST DATA. NOT FOR SUBMISSION. "
                      "None of the numbers describe real weather or real models.")
        warning.runs[0].bold = True
        warning.runs[0].font.color.rgb = RGBColor(0xC0, 0, 0)
    r.doc.add_page_break()

    r.h("Abstract")
    r.p(f"This project discovers weather situation groups from multi-model forecasts and studies how forecast "
        f"skill changes between them. Daily forecasts of {', '.join(summary['models'])} at {summary['locations']} "
        f"Indian locations ({summary['first_date']} to {summary['last_date']}) are compared with the ERA5 "
        f"reanalysis reference. Four clustering algorithms were compared on the training period using forecast "
        f"information only. The selected model, {info['configuration']}, produced {info['n_clusters']} clusters "
        f"with silhouette {info['silhouette']:.3f} and stability (mean ARI) {info['stability_ari']:.3f}. "
        f"{f['separation']} {f['global']} {f['verdict']}")

    r.h("1. Introduction")
    r.p("Numerical Weather Prediction (NWP) models solve physical equations of the atmosphere, and newer AI "
        "models learn from past data. Their errors differ with place, season, lead time and weather. A "
        "multi-model blend can reduce error, and knowing the weather situation may help to choose better "
        "weights. Situations are not labelled in advance, so unsupervised learning is used to discover them.")
    r.h("2. Problem Statement")
    r.p(C.PROBLEM)
    r.h("3. Objectives")
    r.bullets(C.OBJECTIVES, "List Number")
    r.h("4. Existing System")
    r.p("A common simple approach is to use one model, an equal-weight average, or a single set of fixed weights "
        "based on past error. These do not change with the weather situation. Operational centres also use more "
        "advanced statistical post-processing; this project uses the fixed-weight blend as its stated baseline.")
    r.h("5. Proposed System")
    r.p("Forecasts are described by weather and model-disagreement features, grouped by clustering, and each "
        "group is profiled by model error. Global weights form the baseline; cluster-specific weights, shrunk "
        "towards the global weights, form the adaptive extension.")
    r.figure("architecture", "Project architecture")
    r.h("6. Literature Review")
    r.p("Krishnamurti et al. (1999) showed that a weighted multi-model 'superensemble' trained on past forecasts "
        "can outperform individual models. Raftery et al. (2005) used Bayesian model averaging to weight "
        "ensemble members according to past performance. Weather-regime studies such as Michelangeli et al. "
        "(1995) apply clustering to atmospheric circulation, and Ferranti et al. (2015) showed that forecast "
        "skill can depend on the flow regime. Recent AI systems including GraphCast (Lam et al., 2023) and "
        "Pangu-Weather (Bi et al., 2023) report competitive medium-range skill, increasing the number of "
        "forecast sources that could be blended. Standard clustering methods are K-Means, Ward hierarchical "
        "clustering (Ward, 1963) and DBSCAN (Ester et al., 1996). Cluster quality can be judged with the "
        "silhouette (Rousseeuw, 1987), Davies-Bouldin (1979) and Calinski-Harabasz (1974) indices, and "
        "partitions can be compared with the Adjusted Rand Index (Hubert and Arabie, 1985).")

    r.h("7. Dataset Description")
    r.p("Forecasts come from the Open-Meteo Previous Runs API, which returns the value predicted a fixed number "
        "of days before the valid time. The Historical Forecast API was not used for verification because it "
        "joins the first hours of successive runs into one series and so has no defined lead time. The reference "
        "is ERA5 through the Open-Meteo Historical Weather API. ERA5 is a reanalysis (a model-based "
        "reconstruction that assimilates observations), not independent ground truth. Data: Open-Meteo.com, CC BY 4.0.")
    r.table(pd.DataFrame([
        ("Source label", summary["data_source"]), ("Models", ", ".join(f"{k} ({v})" for k, v in cfg["models"].items())),
        ("Lead days", ", ".join(map(str, cfg["lead_days"]))), ("Period", f"{summary['first_date']} to {summary['last_date']}"),
        ("Training / validation end", f"{cfg['splits']['train_end']} / {cfg['splits']['validation_end']}"),
        ("Hourly rows processed", summary["hourly_rows"]), ("Common daily cases kept", summary["cases_kept"]),
        ("Incomplete cases dropped", summary["cases_dropped_incomplete"]),
        ("Retrieved (UTC)", f"{summary['first_retrieval']} to {summary['last_retrieval']}")],
        columns=["Property", "Value"]), "Dataset summary")
    r.table(pd.DataFrame(cfg["locations"])[["name", "region", "latitude", "longitude"]], "Study locations", 2)
    r.table(pd.DataFrame([(v[0], v[1]) for v in VARIABLE_INFO.values()] + [("Wind direction", "degrees")],
                         columns=["Variable", "Unit"]), "Weather variables")

    r.h("8. Data Collection Methodology")
    r.p("The downloader requests one model, location and date chunk at a time, retries failed requests with "
        "increasing delays, respects the free API limits, writes each response atomically with its URL, "
        "parameters and retrieval time, and skips files that already exist.")
    r.figure("data_pipeline", "Data pipeline")

    r.h("9. Data Preprocessing")
    r.p(f"Units are checked against the expected units; physically impossible values are removed; duplicate "
        f"hourly records are removed ({summary['duplicates_removed']} found). Hourly values are aggregated to "
        f"days in {cfg['timezone']}. A daily mean needs {cfg['preprocessing']['min_valid_hours']} valid hours and "
        f"a rain total needs 24. Missing target values are never imputed: a case is kept only when every model "
        f"and the reference are complete. Wind direction is averaged through its vector components.")
    missing = read_table("missing_values_hourly").pivot(index="variable", columns="model", values="missing_percent").reset_index()
    r.table(missing, "Missing hourly values (%) before aggregation", 2)
    r.table(read_table("range_checks"), "Values removed by physical range checks")
    r.table(read_table("outlier_analysis").drop(columns="action"), "Outlier analysis of daily reference values (1.5×IQR rule)", 2)
    r.p("Outliers are retained because extreme weather is real and important. Only the clustering inputs are "
        "clipped to the training 0.5th–99.5th percentiles.")

    r.h("10. Feature Engineering")
    r.p("Features use forecasts only, so neither the reference nor any error can leak into the clusters, and "
        "the same features can be computed for a new forecast. Climatology, clipping limits, imputation values "
        "and scaling are learnt on the training period and saved. Highly correlated features are removed. "
        "Anomalies are relative to the location-and-month mean of one training year, not a long-term climate normal.")
    r.table(read_table("feature_selection").fillna(""), "Feature selection and reasons")

    r.h("11. Clustering Algorithms")
    r.bullets([
        "K-Means repeatedly assigns points to the nearest centre and moves each centre to the mean of its points; it minimises within-cluster squared distance.",
        "Agglomerative (Ward) clustering starts with single points and repeatedly merges the pair that increases within-cluster variance least. It is fitted on a sample; other cases join the nearest centre.",
        "DBSCAN grows clusters from dense regions (at least min_samples neighbours within eps). Isolated points are noise; in the adaptive blend they receive weights computed from all cases.",
        "A Gaussian Mixture Model describes the data as overlapping elliptical groups and is fitted by expectation-maximisation."])
    r.figure("clustering_workflow", "Clustering workflow", 5.8)
    r.p("Selection rule, fixed before results: at least three clusters, smallest cluster at least 3% and noise at "
        "most 15%; prefer stability of at least 0.60; then the best average rank on silhouette, Davies-Bouldin, "
        "Calinski-Harabasz and stability. For scoring only, DBSCAN noise points are given to the nearest cluster so "
        "all algorithms are judged on the same cases. Model errors and test data are not used.")
    comparison = read_table("clustering_comparison")[["algorithm", "configuration", "n_clusters", "silhouette",
                                                     "davies_bouldin", "calinski_harabasz", "stability_ari",
                                                     "noise_share", "eligible", "selected"]]
    shown = comparison.set_index("algorithm").T.reset_index().rename(columns={"index": "measure"})
    for column in shown.columns[1:]:
        shown[column] = shown[column].map(lambda v: f"{v:.3f}" if isinstance(v, float) else str(v))
    r.table(shown, "Best configuration of each algorithm (training period)")
    if (~comparison["eligible"]).any():
        r.p("A row marked not eligible shows that no configuration of that algorithm met the size and noise rules.")
    r.p(f"Selected: {info['configuration']}."
        + ("" if info["met_eligibility"] else " Note: no candidate met all eligibility rules.")
        + ("" if info["met_stability_target"] else " Note: it did not reach the stability target of 0.60."))
    r.figure("cluster_selection", "Elbow, internal indices, stability and BIC")
    r.figure("dbscan_k_distance", "DBSCAN k-distance curve", 5)
    r.figure("dendrogram", "Dendrogram")
    r.figure("pca_all_algorithms", "Cluster assignments of each algorithm in PCA space")
    r.figure("pca_selected", "Selected clusters in PCA space")

    r.h("12. Model Behaviour Analysis")
    profile = read_table("cluster_profiles")
    r.table(profile[["cluster", "label", "records", "percent", "temperature", "humidity", "rainfall"]],
            "Cluster size and average weather (all periods)", 2)
    r.table(profile[["cluster", "wind_speed", "pressure", "pressure_anomaly", "cloud_cover", "lead_day"]],
            "Further cluster averages", 2)
    r.p("Cluster names are generated from these averages. Average lead time is similar across clusters when all "
        "lead days are available for the same dates, because lead time is not a clustering input.")
    for name, label in [("region", "Regional"), ("season", "Seasonal")]:
        r.table(read_table(f"cluster_{name}_distribution").drop(columns="label"), f"{label} distribution of each cluster (%)", 1)
    r.figure("cluster_profile_heatmap", "Feature profile of each cluster")
    r.figure("cluster_distribution", "Cluster frequency in each period", 5.5)
    skill = read_table("cluster_model_skill")
    for variable, (label, unit) in VARIABLE_INFO.items():
        part = skill[(skill["split"] == "test") & (skill["variable"] == variable) & (skill["cluster"] != -99)]
        r.table(part[["cluster", "model", "n", "mae", "rmse", "bias", "correlation"]],
                f"{label} [{unit}]: model skill by cluster, test period")
    direction = skill[(skill["split"] == "test") & (skill["variable"] == "wind_direction") & (skill["cluster"] == -99)]
    r.table(direction[["model", "n", "mae", "rmse", "bias"]], "Wind direction circular errors (degrees), test period", 2)
    rain = read_table("rain_event_skill")
    r.table(rain[(rain["split"] == "test") & (rain["cluster"] == -99)][["model", "threshold_mm", "events", "pod", "far", "csi"]],
            "Rain event detection, test period (POD: detection, FAR: false alarm ratio, CSI: critical success index)")
    r.figure("cluster_model_heatmap", "Cluster-versus-model MAE heatmap, test period", 5.5)
    best = read_table("best_model_by_cluster")
    r.table(best[best["split"] == "test"][["variable", "cluster", "best_model", "mae_advantage", "ci_low", "ci_high", "clear_winner"]],
            "Best model per cluster with 95% weekly block-bootstrap interval of its lead over the runner-up")
    r.bullets(f["changing"])

    r.h("13. Cluster Evaluation")
    r.table(read_table("evaluation_summary"), "Required evaluation summary")
    r.h("13.1 Silhouette Score", 2)
    r.p("For each case, a is the mean distance to its own cluster and b the mean distance to the nearest other "
        "cluster; s = (b − a) / max(a, b). The score is the average of s, from −1 to 1. It is computed on a random "
        "sample and favours compact, round clusters.")
    r.h("13.2 Between-cluster skill separation", 2)
    r.p("r(k,m) = MAE(k,m) / mean over models of MAE(k,·); BSS = sqrt( Σk p(k) · meanm (r(k,m) − r(m))² ), where "
        "r(m) is the same ratio over all cases and p(k) the cluster share. Zero means relative model skill is the "
        "same everywhere. BSS is positive even by chance, so it is compared with shuffled weekly blocks. "
        "Limitations: relative errors are unstable when errors are close to zero (for example dry-day rainfall); "
        "shuffling in time also breaks the link with season, so a significant value may partly reflect season or "
        "region; significance does not imply a practically large effect. Eta squared reports how much of the "
        "variation in average forecast difficulty lies between clusters.")
    r.table(read_table("skill_separation").drop(columns="significant_5pct"), "Skill separation and permutation tests", 4)
    r.h("13.3 Clustering stability", 2)
    r.p(f"{cfg['clustering']['stability_repeats']} times, {cfg['clustering']['stability_fraction']:.0%} of training "
        f"weeks are sampled, the algorithm is refitted and its labels for fixed cases are compared with the "
        f"original using ARI, which is unaffected by label numbering. Mean ARI = {info['stability_ari']:.3f} "
        f"(standard deviation {info['stability_std']:.3f}); mean ARI between refits = {info['stability_pairwise_ari']:.3f}. "
        "This measures sensitivity to sampling, not whether clusters are physically correct.")
    r.figure("stability", "ARI across subsamples", 5)

    r.h("14. Model Evaluation Overview")
    overall = skill[(skill["split"] == "test") & (skill["cluster"] == -99) & (skill["variable"] != "wind_direction")]
    r.table(overall[["variable", "model", "mae", "rmse", "bias", "correlation"]], "Individual model skill, all test cases")
    r.bullets(f["overall"])
    for metric in ("mae", "rmse", "bias"):
        r.figure(f"model_{metric}", f"Model {metric.upper()} on the test period")

    r.h("15. Global Blending Baseline")
    r.p("For each variable, w(m) = (1 / MAE(m)^p) normalised to sum to one. p is selected on the validation "
        "period using weights learnt on training data; final weights use training plus validation. The same "
        "weights apply in all situations. Zero error and missing models are handled explicitly.")
    weights = read_table("blend_weights")
    g = weights[weights["method"] == "global"].pivot(index="variable", columns="model", values="weight").reset_index()
    r.table(g, "Global blend weights")
    r.p(f["global"])

    r.h("16. Adaptive Blending Extension")
    r.p("Weights are computed in each cluster and shrunk to the global weights: w = a·w_cluster + (1 − a)·w_global "
        "with a = days/(days + τ). p and τ are selected on validation data. At prediction time the saved pipeline "
        "assigns the cluster from forecasts alone.")
    a = weights[weights["method"] == "adaptive"].pivot(index=["variable", "cluster"], columns="model", values="weight").reset_index()
    r.table(a, "Cluster-specific weights")
    saved = load_json(config.models_dir() / "blend_weights.json")["variables"]
    r.table(pd.DataFrame([(v, s["global_power"], s["adaptive_power"], s["tau_days"]) for v, s in saved.items()],
                         columns=["variable", "global p", "adaptive p", "tau (days)"]), "Settings chosen on validation data")
    r.figure("blend_weights", "Global and cluster weights", 5.8)

    r.h("17. Dashboard Design")
    r.p("A Streamlit dashboard loads saved tables and models without retraining. Its pages are Overview, Weather "
        "Situation Clusters, Model Performance, Clustering Evaluation, Global Blending, Adaptive Blending, Weather "
        "Explorer and About Project, with sidebar navigation, filters and Plotly charts.")
    shots = config.root() / "reports" / "screenshots"
    for path in sorted(shots.glob("*.png")):
        r.figure(path.stem, f"Dashboard: {path.stem.split('_', 1)[-1].replace('_', ' ')}", folder=shots)

    r.h("18. Experimental Results")
    metrics = read_table("blend_metrics_test")
    for variable, (label, unit) in VARIABLE_INFO.items():
        r.table(metrics[metrics["variable"] == variable][["method", "n", "mae", "rmse", "bias", "correlation"]],
                f"{label} [{unit}]: models and blends, test period")
    r.figure("blend_comparison", "Test MAE of models and blends")
    comp = read_table("blend_comparison_test")
    r.table(comp[["variable", "method", "compared_with", "mae_difference", "ci_low", "ci_high", "verdict"]],
            "Paired MAE differences with 95% intervals (negative favours 'method')", 4)
    r.table(read_table("blend_rain_events_test"), "Blend rain event detection, test period")
    r.table(read_table("blend_metrics_by_cluster_test").query("method in ['Global blend', 'Adaptive blend']")
            [["variable", "cluster", "method", "n", "mae", "rmse"]], "Global and adaptive blend by cluster, test period")

    r.h("19. Discussion")
    r.p(f["separation"])
    r.p(f["global"])
    r.p(f["verdict"])
    r.bullets(f["adaptive"])
    r.bullets(f["reasons"])
    r.p("How this addresses SIH26081: it provides a working chain from several forecast sources to weather "
        "situation discovery, situation-wise skill diagnosis, fixed and adaptive blends, and a forecaster view. "
        "It is an academic prototype, not an operational warning system.")
    r.h("20. Limitations")
    r.bullets(C.LIMITATIONS + [f"Feature anomalies and cluster structure are learnt from one training year "
                               f"(silhouette on test: {info['silhouette_test']:.3f})."])
    r.h("21. Future Scope")
    r.bullets(C.FUTURE)
    r.h("22. Conclusion")
    r.p(f"{info['n_clusters']} weather situation groups were found with {info['algorithm']} "
        f"({', '.join(v for k, v in names.items() if k != '-1')}). {f['separation']} {f['global']} {f['verdict']} "
        "The results are specific to the chosen locations, period and reference dataset.")
    r.h("23. Reproducibility")
    r.p("Install requirements.txt and run python run_pipeline.py. Settings are in config/config.yaml, random seeds "
        "are fixed, and data provenance is saved in data/external/data_provenance.csv.")
    r.h("24. References")
    r.bullets(C.REFERENCES, "List Number 2")

    path = config.root() / "reports" / "INT396_Project_Report.docx"
    r.doc.save(path)
    return path


def run(cfg=None):
    path = build()
    get_logger("report").info("Report saved: %s", path)


if __name__ == "__main__":
    run()
