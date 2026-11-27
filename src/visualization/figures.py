"""STEP 8 - Create every figure used by the report and slides (reports/figures).

Command: python -m src.visualization.figures
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.cluster.hierarchy import dendrogram, linkage

from src import config
from src.utils import VARIABLE_INFO, get_logger, load_json, read_processed, read_table

INK, BLUE, PALE = "#14232E", "#0B6E99", "#E6F1F6"
# colour-blind friendly (Okabe-Ito)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#8C6D1F", "#555555"]


def save(fig, name):
    fig.savefig(config.figures_dir() / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def flow_diagram(name, title, rows):
    """rows: list of lists of box texts, drawn top to bottom."""
    fig, ax = plt.subplots(figsize=(10, 1.25 * len(rows) + 0.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(rows))
    ax.axis("off")
    ax.set_title(title, color=INK, fontsize=14, weight="bold")
    for i, row in enumerate(rows):
        y = len(rows) - i - 0.5
        width = 0.96 / len(row)
        for j, text in enumerate(row):
            x = 0.02 + j * width
            ax.add_patch(FancyBboxPatch((x + 0.012, y - 0.30), width - 0.024, 0.60,
                                        boxstyle="round,pad=0.004", fc=PALE, ec=BLUE, lw=1.3))
            ax.text(x + width / 2, y, text, ha="center", va="center", fontsize=9.5, color=INK)
        if i < len(rows) - 1:
            ax.annotate("", xy=(0.5, y - 0.68), xytext=(0.5, y - 0.32), arrowprops={"arrowstyle": "->", "color": INK})
    save(fig, name)


def diagrams():
    flow_diagram("architecture", "Project architecture", [
        ["Open-Meteo Previous Runs API\nECMWF · GFS · ICON forecasts", "Open-Meteo Archive API\nERA5 reanalysis reference"],
        ["Cleaning and daily aggregation"],
        ["Situation features\n(forecasts only)", "Model errors\n(forecast − ERA5)"],
        ["Clustering\n(weather situations)", "Behaviour analysis\nper cluster"],
        ["Global blend\n(fixed weights)", "Adaptive blend\n(weights per cluster)"],
        ["Test-period evaluation", "Streamlit dashboard", "Report and slides"]])
    flow_diagram("data_pipeline", "Data pipeline", [
        ["Download in chunks\nretry · rate limit · cache"], ["data/raw  (compressed JSON)"],
        ["Unit check · range check\nduplicate removal · missing analysis"],
        ["Daily aggregation\nlocation × date × lead × model"],
        ["forecasts\n.csv", "reference_weather\n.csv", "merged_weather\n_data.csv", "model_skill\n_data.csv"],
        ["clustering_features.csv"]])
    flow_diagram("clustering_workflow", "Clustering workflow", [
        ["Training-period features only"], ["Impute → clip → standardise"],
        ["K-Means", "Agglomerative", "DBSCAN", "Gaussian Mixture"],
        ["Silhouette · Davies-Bouldin · Calinski-Harabasz · Elbow"],
        ["Stability: refit on 80% of weeks, compare with ARI"],
        ["Pre-declared selection rule"], ["Assign validation and test cases\nthen profile model skill"]])


def clustering_figures():
    candidates = read_table("clustering_all_candidates")
    assignments = read_processed("cluster_assignments")
    names = {int(k): v for k, v in load_json(config.models_dir() / "cluster_labels.json").items()}

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    kmeans = candidates[candidates["algorithm"] == "KMeans"]
    axes[0, 0].plot(kmeans["n_clusters"], kmeans["inertia"], "o-", color=BLUE)
    axes[0, 0].set_title("Elbow method (K-Means inertia)")
    panels = [("silhouette", "Silhouette (higher better)"), ("davies_bouldin", "Davies-Bouldin (lower better)"),
              ("calinski_harabasz", "Calinski-Harabasz (higher better)"), ("stability_ari", "Stability ARI (higher better)")]
    for ax, (column, title) in zip(axes.ravel()[1:], panels):
        for i, algorithm in enumerate(["KMeans", "Agglomerative", "GaussianMixture"]):
            part = candidates[candidates["algorithm"] == algorithm]
            ax.plot(part["n_clusters"], part[column], "o-", label=algorithm, color=PALETTE[i])
        ax.set_title(title)
    gmm = candidates[candidates["algorithm"] == "GaussianMixture"]
    axes[1, 2].plot(gmm["n_clusters"], gmm["bic"], "o-", color=PALETTE[2])
    axes[1, 2].set_title("Gaussian Mixture BIC (lower better)")
    for ax in axes.ravel():
        ax.set_xlabel("number of clusters")
        ax.grid(alpha=0.25)
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "cluster_selection")

    curve = read_table("dbscan_k_distance")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (m, part) in enumerate(curve.groupby("min_samples")):
        ax.plot(part["quantile"] * 100, part["k_distance"], label=f"min_samples={m}", color=PALETTE[i])
    ax.set(xlabel="percentile of points", ylabel="distance to k-th neighbour", title="DBSCAN k-distance curve")
    ax.legend()
    save(fig, "dbscan_k_distance")

    sample = assignments.sample(min(5000, len(assignments)), random_state=1)
    labels = [c for c in sample.columns if c.startswith("label_")]
    fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 3.8), sharex=True, sharey=True)
    for ax, column in zip(np.atleast_1d(axes), labels):
        for value in sorted(sample[column].unique()):
            part = sample[sample[column] == value]
            ax.scatter(part["pc1"], part["pc2"], s=3, alpha=0.5,
                       color="#BBBBBB" if value < 0 else PALETTE[value % len(PALETTE)])
        ax.set_title(column.replace("label_", ""))
        ax.set_xlabel("PC1")
    np.atleast_1d(axes)[0].set_ylabel("PC2")
    save(fig, "pca_all_algorithms")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for value in sorted(sample["cluster"].unique()):
        part = sample[sample["cluster"] == value]
        ax.scatter(part["pc1"], part["pc2"], s=5, alpha=0.55, label=f"{value}: {names[value]}",
                   color="#BBBBBB" if value < 0 else PALETTE[value % len(PALETTE)])
    ratio = load_json(config.models_dir() / "cluster_info.json")["pca_explained_variance"]
    ax.set(xlabel=f"PC1 ({ratio[0]:.0%} of variance)", ylabel=f"PC2 ({ratio[1]:.0%} of variance)",
           title="Selected clusters in two dimensions (PCA)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), markerscale=3)
    save(fig, "pca_selected")

    features = read_processed("clustering_features")
    builder_features = load_json(config.models_dir() / "cluster_info.json")["features"]
    train = features["split"] == "train"
    X = features.loc[train, builder_features]
    X = (X - X.mean()) / X.std()
    rows = X.sample(min(400, len(X)), random_state=1)
    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(linkage(rows.to_numpy(), method="ward"), ax=ax, truncate_mode="lastp", p=30, no_labels=True)
    ax.set_title("Hierarchical (Ward) dendrogram - random sample of training cases")
    save(fig, "dendrogram")

    table = features.merge(assignments[["location", "date", "lead_day", "cluster"]].assign(
        date=lambda d: pd.to_datetime(d["date"])), on=["location", "date", "lead_day"])
    z = (table[builder_features] - table[builder_features].mean()) / table[builder_features].std()
    centre = z.groupby(table["cluster"]).mean()
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(centre) + 2.5))
    heatmap(ax, centre.to_numpy(), [f"{c}: {names[c]}" for c in centre.index], builder_features,
            "Cluster profile (standard deviations from the overall average)", "RdBu_r", centre=True)
    save(fig, "cluster_profile_heatmap")

    counts = assignments.groupby(["cluster", "split"]).size().unstack(fill_value=0)
    counts = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.reindex(columns=["train", "validation", "test"]).plot.bar(ax=ax, color=PALETTE[:3])
    ax.set(ylabel="% of period", xlabel="cluster", title="Share of each weather situation by period")
    save(fig, "cluster_distribution")

    repeats = read_table("stability_repeats")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(repeats["repeat"], repeats["ari"], color=BLUE)
    ax.axhline(0.6, ls="--", color=INK, lw=1)
    ax.set(ylim=(min(0, repeats["ari"].min()), 1.02), xlabel="subsample repeat", ylabel="ARI",
           title="Stability of the selected clustering")
    save(fig, "stability")


def heatmap(ax, values, rows, columns, title, cmap="YlOrRd", centre=False, fmt="{:.2f}"):
    limit = np.nanmax(np.abs(values)) if centre else None
    image = ax.imshow(values, cmap=cmap, aspect="auto", vmin=-limit if centre else None, vmax=limit)
    ax.set_xticks(range(len(columns)), columns, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                rgba = image.cmap(image.norm(values[i, j]))
                dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.5
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if dark else "black")
    ax.set_title(title)


def skill_figures():
    skill = read_table("cluster_model_skill")
    test = skill[(skill["split"] == "test") & (skill["cluster"] != -99) & (skill["variable"] != "wind_direction")]
    variables = list(VARIABLE_INFO)
    clusters = sorted(test["cluster"].unique())
    fig, axes = plt.subplots(len(variables), 1, figsize=(8, len(variables) * (0.45 * len(clusters) + 1.5)))
    for ax, variable in zip(axes, variables):
        wide = test[test["variable"] == variable].pivot(index="cluster", columns="model", values="mae")
        relative = wide.div(wide.mean(axis=1), axis=0)
        heatmap(ax, wide.to_numpy(), [f"Cluster {c}" for c in wide.index], list(wide.columns),
                f"{VARIABLE_INFO[variable][0]}: test MAE [{VARIABLE_INFO[variable][1]}] (colour = relative to row mean)")
        ax.images[0].set_data(relative.to_numpy())
        ax.images[0].set_clim(np.nanmin(relative.to_numpy()), np.nanmax(relative.to_numpy()))
        for text, value in zip(ax.texts, wide.to_numpy()[np.isfinite(wide.to_numpy())]):
            text.set_color("black")
            text.set_bbox({"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5})
    fig.tight_layout()
    save(fig, "cluster_model_heatmap")

    overall = skill[(skill["split"] == "test") & (skill["cluster"] == -99)]
    for metric in ("mae", "rmse", "bias"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
        for ax, variable in zip(axes.ravel(), variables):
            part = overall[overall["variable"] == variable]
            ax.bar(part["model"], part[metric], color=PALETTE[:len(part)])
            ax.set_title(f"{VARIABLE_INFO[variable][0]}\n{metric.upper()} [{VARIABLE_INFO[variable][1]}]", fontsize=10)
            ax.axhline(0, color=INK, lw=0.6)
        fig.tight_layout()
        save(fig, f"model_{metric}")


def blend_figures():
    metrics = read_table("blend_metrics_test")
    methods = list(dict.fromkeys(metrics["method"]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, variable in zip(axes.ravel(), VARIABLE_INFO):
        part = metrics[metrics["variable"] == variable].set_index("method").reindex(methods)
        ax.barh(methods, part["mae"], color=[BLUE if "blend" in m else "#9AAAB5" for m in methods])
        ax.invert_yaxis()
        for i, value in enumerate(part["mae"]):
            ax.text(value, i, f" {value:.3f}", va="center", fontsize=8)
        ax.set_xlim(0, part["mae"].max() * 1.18)
        ax.set_title(f"{VARIABLE_INFO[variable][0]}\ntest MAE [{VARIABLE_INFO[variable][1]}]", fontsize=10)
    fig.tight_layout()
    save(fig, "blend_comparison")

    weights = read_table("blend_weights")
    variables = list(VARIABLE_INFO)
    fig, axes = plt.subplots(len(variables), 1, figsize=(9, 2.3 * len(variables)))
    for ax, variable in zip(axes, variables):
        part = weights[weights["variable"] == variable].copy()
        part["row"] = np.where(part["method"] == "global", "Global", "Cluster " + part["cluster"].astype(str))
        wide = part.pivot(index="row", columns="model", values="weight")
        wide = wide.loc[list(dict.fromkeys(part["row"]))]
        wide.plot.barh(stacked=True, ax=ax, color=PALETTE[:3], legend=ax is axes[0])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), ylabel="", title=f"Blend weights: {VARIABLE_INFO[variable][0]}")
    axes[0].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    save(fig, "blend_weights")


def run(cfg=None):
    diagrams()
    clustering_figures()
    skill_figures()
    blend_figures()
    get_logger("figures").info("Figures saved to %s", config.figures_dir())


if __name__ == "__main__":
    run()
