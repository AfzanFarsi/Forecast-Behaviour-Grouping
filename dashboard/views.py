"""One function per dashboard page."""
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import data
from src import config
from src.reporting import content
from src.utils import SCALAR_VARIABLES, VARIABLE_INFO

COLOURS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#8C6D1F", "#555555"]
MODEL_COLOURS = {"ECMWF": "#0072B2", "GFS": "#E69F00", "ICON": "#009E73", "Equal-weight blend": "#999999",
                 "Global blend": "#555555", "Adaptive blend": "#CC79A7", "ERA5 reference": "#000000"}


def style():
    st.markdown("""<style>
    .block-container {padding-top: 2.2rem; max-width: 1300px;}
    .hero {background: linear-gradient(100deg,#0F2A3D,#0B6E99); color:#fff; padding:18px 24px;
           border-radius:12px; margin-bottom:14px;}
    .hero h1 {color:#fff; font-size:1.55rem; margin:0; padding:0; letter-spacing:.06em;}
    .hero p {margin:4px 0 0; opacity:.9;}
    /* sidebar menu: same light theme colours, highlighted current page */
    [data-testid="stSidebarHeader"] {height:auto; padding-bottom:.6rem;}
    [data-testid="stSidebarHeader"] img {height:3.2rem; max-width:100%;}
    [data-testid="stNavSectionHeader"] {font-size:.9rem; font-weight:600; margin-top:.8rem;}
    [data-testid="stSidebarNavLink"] {border-radius:8px; padding:.4rem .65rem; margin-top:.1rem; margin-bottom:.1rem;}
    [data-testid="stSidebarNavLink"] span {font-size:.95rem; white-space:normal;}
    [data-testid="stSidebarNavLink"]:hover {background:#E0EAF1;}
    [data-testid="stSidebarNavLink"][aria-current="page"] {background:#D3E4EE;}
    [data-testid="stSidebarNavLink"][aria-current="page"] span {color:#0B6E99; font-weight:600;}
    div[data-testid="stMetric"] {background:#EEF3F7; border-left:4px solid #0B6E99; border-radius:8px; padding:10px 14px;}
    </style>""", unsafe_allow_html=True)


def header():
    st.markdown('<div class="hero"><h1>FORECAST BEHAVIOUR ANALYTICS</h1>'
                '<p>Intelligent Multi-Model Weather Forecast Blending System</p></div>', unsafe_allow_html=True)


def chart(figure, key=None):
    figure.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    st.plotly_chart(figure, use_container_width=True, key=key)


def show(frame, digits=3):
    st.dataframe(frame.round(digits), use_container_width=True, hide_index=True)


def label_of(variable):
    return f"{VARIABLE_INFO[variable][0]} [{VARIABLE_INFO[variable][1]}]"


def pick_variable(key):
    return st.selectbox("Weather variable", SCALAR_VARIABLES, format_func=label_of, key=key)


def cluster_text(cluster):
    return f"{cluster}: {data.labels().get(cluster, 'Cluster')}"


def setup_help():
    st.warning("Results have not been generated yet.")
    st.markdown("Run these commands in the project folder, then refresh this page:")
    st.code("python -m src.data_collection.downloader --check\npython run_pipeline.py", language="powershell")
    with st.expander("Missing files"):
        st.write(data.missing_files())


def overview():
    summary, info = data.summary(), data.info()
    st.subheader("Overview")
    st.write(content.PROBLEM)
    row = st.columns(3)
    row[0].metric("Locations", summary["locations"])
    row[1].metric("Forecast cases (location × date × lead)", f"{summary['cases_kept']:,}")
    row[2].metric("Forecast models", ", ".join(summary["models"]))
    row = st.columns(3)
    row[0].metric("Discovered situations", info["n_clusters"])
    row[1].metric("Selected algorithm", info["algorithm"])
    row[2].metric("Period", f"{summary['first_date'][:7]} to {summary['last_date'][:7]}")
    left, right = st.columns([1, 1])
    with left:
        locations = pd.DataFrame(config.load_config()["locations"])
        locations = locations[locations["name"].isin(data.processed("forecasts")["location"].unique())]
        # a plain latitude/longitude plot: works offline and draws no political boundaries
        figure = px.scatter(locations, x="longitude", y="latitude", color="region", text="name",
                            color_discrete_sequence=COLOURS, title="Study locations (latitude and longitude)")
        figure.update_traces(marker_size=11, textposition="top center", textfont_size=10)
        figure.update_xaxes(range=[66, 97], title="Longitude (°E)")
        figure.update_yaxes(range=[6, 37], title="Latitude (°N)", scaleanchor="x", scaleratio=1.07)
        figure.update_layout(height=520)
        chart(figure)
    with right:
        st.markdown("**Dataset summary**")
        show(pd.DataFrame({"Item": ["Hourly rows processed", "Distinct dates", "Incomplete cases dropped",
                                    "Duplicates removed", "Reference dataset", "Retrieved (UTC)"],
                           "Value": [f"{summary['hourly_rows']:,}", str(summary["dates"]),
                                     str(summary["cases_dropped_incomplete"]), str(summary["duplicates_removed"]),
                                     "ERA5 reanalysis", summary["last_retrieval"][:10]]}))
        st.markdown("**How it works:** forecasts → weather-situation features → clustering → model skill per "
                    "situation → global and adaptive blends → test-period evaluation.")


def clusters():
    st.subheader("Weather Situation Clusters")
    table = data.cases()
    names = data.labels()
    c1, c2, c3 = st.columns(3)
    regions = c1.multiselect("Region", sorted(table["region"].unique()), key="cl_region")
    seasons = c2.multiselect("Season", sorted(table["season"].unique()), key="cl_season")
    leads = c3.multiselect("Lead day", sorted(table["lead_day"].unique()), key="cl_lead")
    view = table
    for column, chosen in [("region", regions), ("season", seasons), ("lead_day", leads)]:
        if chosen:
            view = view[view[column].isin(chosen)]
    if view.empty:
        st.info("No cases match these filters.")
        return
    view = view.assign(situation=view["cluster"].map(cluster_text))
    order = [cluster_text(c) for c in sorted(table["cluster"].unique())]
    colours = {name: ("#BBBBBB" if name.startswith("-1") else COLOURS[i % len(COLOURS)]) for i, name in enumerate(order)}
    left, right = st.columns([2, 3])
    with left:
        counts = view["situation"].value_counts().reindex(order).dropna().reset_index()
        counts.columns = ["situation", "cases"]
        figure = px.bar(counts, x="cases", y="situation", orientation="h", color="situation",
                        color_discrete_map=colours, title="Cluster distribution")
        figure.update_layout(showlegend=False, yaxis={"autorange": "reversed", "title": ""})
        chart(figure)
    with right:
        sample = view.sample(min(4000, len(view)), random_state=1)
        figure = px.scatter(sample, x="pc1", y="pc2", color="situation", color_discrete_map=colours,
                            category_orders={"situation": order}, opacity=0.6, title="PCA 2D view of clusters",
                            hover_data=["location", "lead_day", "temperature", "humidity", "rainfall"])
        figure.update_traces(marker_size=4)
        chart(figure)
    selected = st.selectbox("Inspect one situation", sorted(view["cluster"].unique()), format_func=cluster_text)
    part = view[view["cluster"] == selected]
    cols = st.columns(4)
    items = [("Cases", f"{len(part):,}"), ("Share of selection", f"{100 * len(part) / len(view):.1f}%"),
             ("Temperature", f"{part['temperature'].mean():.1f} °C"), ("Humidity", f"{part['humidity'].mean():.0f} %"),
             ("Rainfall", f"{part['rainfall'].mean():.1f} mm/day"), ("Wind speed", f"{part['wind_speed'].mean():.1f} m/s"),
             ("Pressure", f"{part['pressure'].mean():.0f} hPa"), ("Cloud cover", f"{part['cloud_cover'].mean():.0f} %")]
    for i, (name, value) in enumerate(items):
        cols[i % 4].metric(name, value)
    st.caption(f"Average lead time: {part['lead_day'].mean():.2f} days. Surface pressure also depends on altitude; "
               "clustering uses the pressure anomaly.")
    left, right = st.columns(2)
    with left:
        share = part["region"].value_counts(normalize=True).mul(100).reset_index()
        share.columns = ["region", "percent"]
        chart(px.bar(share, x="region", y="percent", title="Regional distribution",
                     color_discrete_sequence=[COLOURS[0]]))
    with right:
        share = part["season"].value_counts(normalize=True).mul(100).reset_index()
        share.columns = ["season", "percent"]
        chart(px.bar(share, x="season", y="percent", title="Seasonal distribution",
                     color_discrete_sequence=[COLOURS[2]],
                     category_orders={"season": ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]}))
    feature = st.selectbox("Compare a weather feature across clusters",
                           ["temperature", "temperature_anomaly", "humidity", "rainfall", "wind_speed",
                            "pressure_anomaly", "cloud_cover"], format_func=lambda v: v.replace("_", " "))
    figure = px.box(sample, x="situation", y=feature, color="situation", color_discrete_map=colours,
                    category_orders={"situation": order}, title=f"{feature.replace('_', ' ').title()} by cluster")
    figure.update_layout(showlegend=False, xaxis_title="")
    chart(figure)


def performance():
    st.subheader("Model Performance")
    skill = data.table("cluster_model_skill")
    c1, c2 = st.columns(2)
    split = c1.selectbox("Period", ["test", "validation", "train"])
    variable = c2.selectbox("Weather variable", SCALAR_VARIABLES + ["wind_direction"],
                            format_func=lambda v: label_of(v) if v in VARIABLE_INFO else "Wind direction [degrees]")
    part = skill[(skill["split"] == split) & (skill["variable"] == variable)]
    overall = part[part["cluster"] == -99]
    for column, metric, title in zip(st.columns(3), ["mae", "rmse", "bias"], ["MAE", "RMSE", "Bias (forecast − ERA5)"]):
        with column:
            figure = px.bar(overall, x="model", y=metric, color="model", color_discrete_map=MODEL_COLOURS, title=title)
            figure.update_layout(showlegend=False)
            chart(figure, key=f"overall_{metric}")
    by_cluster = part[part["cluster"] != -99].copy()
    if by_cluster.empty:
        st.info("No cases for this period.")
        return
    by_cluster["situation"] = by_cluster["cluster"].map(cluster_text)
    metric = st.radio("Metric by cluster", ["mae", "rmse", "bias", "correlation"], horizontal=True,
                      format_func=str.upper)
    if variable == "wind_direction" and metric == "correlation":
        st.info("Linear correlation is not meaningful for directions.")
    else:
        chart(px.bar(by_cluster, x="situation", y=metric, color="model", barmode="group",
                     color_discrete_map=MODEL_COLOURS, title=f"{metric.upper()} by weather situation"))
        wide = by_cluster.pivot(index="situation", columns="model", values=metric)
        if metric in ("mae", "rmse"):
            colour = wide.div(wide.mean(axis=1), axis=0)
            note = "Colour: error relative to the cluster's model average (blue = better). Numbers: actual values."
            scale = "RdBu_r"
        else:
            colour, scale, note = wide, "RdBu", "Cluster-versus-model values."
        figure = go.Figure(go.Heatmap(z=colour.values, x=list(wide.columns), y=list(wide.index),
                                      text=wide.round(3).values, texttemplate="%{text}", colorscale=scale,
                                      zmid=1 if metric in ("mae", "rmse") else None, showscale=False))
        figure.update_layout(title="Cluster-versus-model heatmap", yaxis_autorange="reversed",
                             height=140 + 55 * len(wide))
        chart(figure)
        st.caption(note)
    show(by_cluster[["cluster", "label", "model", "n", "dates", "mae", "rmse", "bias", "correlation"]])
    if split != "validation" and variable != "wind_direction":
        best = data.table("best_model_by_cluster")
        st.markdown("**Best model per cluster** (a clear winner has a 95% block-bootstrap interval above zero)")
        show(best[(best["split"] == split) & (best["variable"] == variable)]
             [["cluster", "label", "best_model", "second_model", "mae_advantage", "ci_low", "ci_high",
               "clear_winner", "dates"]], 4)
    if variable == "rainfall":
        rain = data.table("rain_event_skill")
        st.markdown("**Rain event detection** (POD higher is better, FAR lower is better, CSI higher is better)")
        show(rain[(rain["split"] == split)][["label", "model", "threshold_mm", "events", "pod", "far", "csi"]])


def evaluation():
    st.subheader("Clustering Evaluation")
    info = data.info()
    row = st.columns(4)
    row[0].metric("Silhouette (train)", f"{info['silhouette']:.3f}")
    row[1].metric("Davies-Bouldin", f"{info['davies_bouldin']:.3f}")
    row[2].metric("Calinski-Harabasz", f"{info['calinski_harabasz']:.0f}")
    row[3].metric("Stability (mean ARI)", f"{info['stability_ari']:.3f}")
    st.markdown("**Required summary**")
    st.table(data.table("evaluation_summary").set_index("Metric"))
    st.markdown(f"**Selected:** {info['configuration']}")
    if not info["met_eligibility"] or not info["met_stability_target"]:
        st.warning("The selected model did not meet every pre-set target. Interpret the clusters with caution.")
    candidates = data.table("clustering_all_candidates")
    show(data.table("clustering_comparison")[["algorithm", "configuration", "n_clusters", "silhouette",
                                              "davies_bouldin", "calinski_harabasz", "stability_ari",
                                              "noise_share", "eligible", "selected"]])
    metric = st.selectbox("Metric against number of clusters",
                          ["silhouette", "davies_bouldin", "calinski_harabasz", "stability_ari", "inertia", "bic"],
                          format_func=lambda v: v.replace("_", " ").title())
    part = candidates[(candidates["algorithm"] != "DBSCAN") & candidates[metric].notna()]
    chart(px.line(part, x="n_clusters", y=metric, color="algorithm", markers=True,
                  color_discrete_sequence=COLOURS, title="Inertia is for the elbow method; BIC for Gaussian Mixture"))
    with st.expander("All candidates, including DBSCAN settings"):
        show(candidates)
    st.markdown("### Between-cluster skill separation")
    separation = data.table("skill_separation")
    long = separation.melt(["split", "variable"], ["skill_separation", "shuffled_mean"], "kind", "value")
    long["kind"] = long["kind"].map({"skill_separation": "Observed", "shuffled_mean": "Shuffled labels (chance)"})
    chart(px.bar(long, x="variable", y="value", color="kind", barmode="group", facet_col="split",
                 color_discrete_sequence=[COLOURS[0], "#BBBBBB"]))
    show(separation, 4)
    st.caption("BSS is the typical shift in relative model error between clusters. p-values come from shuffling "
               "weekly blocks; p_value_holm corrects for testing several variables. Significance can partly "
               "reflect season or region and does not guarantee a useful size of effect.")
    st.markdown("### Stability")
    figure = px.bar(data.table("stability_repeats"), x="repeat", y="ari", title="ARI for each 80% weekly subsample",
                    color_discrete_sequence=[COLOURS[0]])
    figure.add_hline(y=0.6, line_dash="dash")
    chart(figure)


def _weights_chart(frame, x, title):
    figure = px.bar(frame, x=x, y="weight", color="model", color_discrete_map=MODEL_COLOURS, title=title,
                    text=frame["weight"].map("{:.0%}".format))
    figure.update_layout(yaxis_tickformat=".0%", xaxis_title="")
    chart(figure)


def global_blending():
    st.subheader("Global Blending (mandatory baseline)")
    st.write("One fixed set of weights per variable, learnt before the test period and used in every situation.")
    variable = pick_variable("global_variable")
    weights = data.table("blend_weights")
    part = weights[(weights["method"] == "global") & (weights["variable"] == variable)]
    columns = st.columns(len(part))
    for column, row in zip(columns, part.itertuples()):
        column.metric(f"{row.model} weight", f"{row.weight:.1%}")
    metrics = data.table("blend_metrics_test")
    models = data.summary()["models"]
    view = metrics[(metrics["variable"] == variable) & metrics["method"].isin(models + ["Equal-weight blend", "Global blend"])]
    for column, metric in zip(st.columns(2), ["mae", "rmse"]):
        with column:
            figure = px.bar(view, x="method", y=metric, color="method", color_discrete_map=MODEL_COLOURS,
                            title=f"Test {metric.upper()}")
            figure.update_layout(showlegend=False, xaxis_title="")
            chart(figure, key=f"g_{metric}")
    show(view[["method", "n", "mae", "rmse", "bias", "correlation"]])
    predictions = data.processed("blend_predictions_test")
    c1, c2 = st.columns(2)
    place = c1.selectbox("Location", sorted(predictions["location"].unique()), key="g_place")
    lead = c2.selectbox("Lead day", sorted(predictions["lead_day"].unique()), key="g_lead")
    series = predictions[(predictions["variable"] == variable) & (predictions["location"] == place)
                         & (predictions["lead_day"] == lead)].sort_values("date")
    figure = go.Figure()
    for name, column, dash in [("ERA5 reference", "reference", "dot"), ("Global blend", "Global blend", "solid")]:
        full = series.set_index("date")[column].asfreq("D")  # gaps stay visible
        figure.add_trace(go.Scatter(x=full.index, y=full.values, name=name,
                                    line=dict(color=MODEL_COLOURS[name], dash=dash)))
    figure.update_layout(title=f"Baseline blended forecast, {place}, test period", yaxis_title=label_of(variable))
    chart(figure)


def adaptive_blending():
    st.subheader("Adaptive (cluster-conditioned) Blending")
    st.write("Each weather situation has its own weights, pulled towards the global weights when data are limited.")
    variable = pick_variable("adaptive_variable")
    weights = data.table("blend_weights")
    part = weights[weights["variable"] == variable].copy()
    part["situation"] = [("Global" if m == "global" else cluster_text(c)) for m, c in zip(part["method"], part["cluster"])]
    _weights_chart(part, "situation", "Model weights by weather situation")
    skill = data.table("cluster_model_skill")
    reliability = skill[(skill["split"] == "test") & (skill["variable"] == variable) & (skill["cluster"] != -99)].copy()
    reliability["situation"] = reliability["cluster"].map(cluster_text)
    chart(px.bar(reliability, x="situation", y="mae", color="model", barmode="group",
                 color_discrete_map=MODEL_COLOURS, title="Model reliability by situation (test MAE, lower is better)"))
    metrics = data.table("blend_metrics_test")
    view = metrics[metrics["variable"] == variable]
    st.markdown("**Individual models, global blend and adaptive blend (test period)**")
    show(view[["method", "n", "mae", "rmse", "bias", "correlation"]], 4)
    comparison = data.table("blend_comparison_test")
    row = comparison[(comparison["variable"] == variable) & (comparison["method"] == "Adaptive blend")].iloc[0]
    message = (f"Adaptive vs global: MAE difference {row['mae_difference']:+.4f} {VARIABLE_INFO[variable][1]} "
               f"(95% interval {row['ci_low']:+.4f} to {row['ci_high']:+.4f}); {row['verdict']}. "
               "Negative means adaptive is better.")
    {"significantly better": st.success, "significantly worse": st.error}.get(row["verdict"], st.info)(message)
    by_cluster = data.table("blend_metrics_by_cluster_test")
    pair = by_cluster[(by_cluster["variable"] == variable)
                      & by_cluster["method"].isin(["Global blend", "Adaptive blend"])].copy()
    pair["situation"] = pair["cluster"].map(cluster_text)
    chart(px.bar(pair, x="situation", y="mae", color="method", barmode="group", color_discrete_map=MODEL_COLOURS,
                 title="Global versus adaptive MAE in each situation"))
    st.markdown("**All variables**")
    show(comparison[comparison["method"] == "Adaptive blend"]
         [["variable", "mae_difference", "ci_low", "ci_high", "improvement_percent", "verdict"]], 4)


def explorer():
    st.subheader("Weather Explorer")
    table = data.cases()
    c1, c2, c3, c4 = st.columns(4)
    place = c1.selectbox("Location", sorted(table["location"].unique()))
    part = table[table["location"] == place]
    options = ["All"] + sorted(part["cluster"].unique())
    situation = c2.selectbox("Weather situation", options,
                             format_func=lambda c: "All situations" if c == "All" else cluster_text(c))
    if situation != "All":
        part = part[part["cluster"] == situation]
    lead = c4.selectbox("Lead day", sorted(part["lead_day"].unique()))
    part = part[part["lead_day"] == lead]
    dates = sorted(part["date"].dt.date.unique())
    day = c3.selectbox(f"Date ({len(dates)} available)", dates, index=len(dates) - 1)
    case = part[part["date"].dt.date == day].iloc[0]
    st.info(f"Situation **{cluster_text(case['cluster'])}** · period: {case['split']} · season: {case['season']}")
    cols = st.columns(5)
    for column, (name, value) in zip(cols, [
            ("Temperature", f"{case['temperature']:.1f} °C"), ("Humidity", f"{case['humidity']:.0f} %"),
            ("Rain", f"{case['rainfall']:.1f} mm"), ("Wind", f"{case['wind_speed']:.1f} m/s"),
            ("Cloud", f"{case['cloud_cover']:.0f} %")]):
        column.metric(f"{name} (model mean)", value)
    forecasts = data.processed("forecasts")
    chosen = forecasts[(forecasts["location"] == place) & (forecasts["date"].dt.date == day)
                       & (forecasts["lead_day"] == lead)]
    from src.inference import predict
    result = predict(chosen, data.artifacts())
    reference = data.processed("reference_weather")
    observed = reference[(reference["location"] == place) & (reference["date"].dt.date == day)].iloc[0]
    result["ERA5 reference"] = [observed[v] for v in result["variable"]]
    models = data.summary()["models"]
    shown = result[["variable"] + models + ["global_blend", "adaptive_blend", "ERA5 reference"]]
    shown = shown.rename(columns={"global_blend": "Global blend", "adaptive_blend": "Adaptive blend"})
    st.markdown("**Forecast comparison**")
    show(shown.assign(variable=shown["variable"].map(label_of)), 2)
    if case["split"] != "test":
        st.caption("This date was used to learn the clusters or weights, so it is not an independent test.")
    variable = pick_variable("explorer_variable")
    values = shown[shown["variable"] == variable].drop(columns="variable").melt(var_name="source", value_name="value")
    figure = px.bar(values, x="source", y="value", color="source", color_discrete_map=MODEL_COLOURS,
                    title=f"{label_of(variable)} on {day}")
    figure.update_layout(showlegend=False, xaxis_title="")
    chart(figure)


def about():
    st.subheader("About Project")
    st.markdown("### Problem statement")
    st.write(content.PROBLEM)
    st.markdown("### Objectives")
    st.markdown("\n".join(f"{i}. {text}" for i, text in enumerate(content.OBJECTIVES, 1)))
    st.markdown("### Methodology")
    st.markdown("1. Download lead-time-specific forecasts and ERA5 reference data.\n"
                "2. Clean and aggregate to daily values.\n3. Build forecast-only situation features.\n"
                "4. Compare K-Means, Agglomerative, DBSCAN and Gaussian Mixture clustering.\n"
                "5. Measure model skill in each cluster.\n6. Build global and adaptive blends and test them "
                "on a later period.")
    st.markdown("### Dataset sources")
    st.markdown("- [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) (forecasts)\n"
                "- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) "
                "(ERA5 reanalysis reference)\n- [Licence: CC BY 4.0](https://open-meteo.com/en/licence)")
    st.markdown("### Limitations")
    st.markdown("\n".join(f"- {text}" for text in content.LIMITATIONS))
    st.markdown("### Student and project information")
    st.table(pd.DataFrame(content.STUDENT, columns=["Item", "Detail"]).set_index("Item"))
