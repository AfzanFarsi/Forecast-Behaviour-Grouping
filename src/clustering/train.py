"""STEP 4 - Train, compare and select clustering models (training period only).

Selection rule (decided BEFORE looking at any result):
  1. Eligible: at least `min_clusters` clusters, smallest cluster >= 3% of data,
     noise <= 15%.
  2. If any eligible candidate has stability (mean ARI) >= 0.60, keep only those.
  Noise points are given to their nearest cluster when scoring, so every
  algorithm is judged on the same cases.
  3. Rank candidates on Silhouette (high), Davies-Bouldin (low),
     Calinski-Harabasz (high) and stability (high); choose the best average rank.
Forecast errors and test data are never used for this choice.

Command: python -m src.clustering.train
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score, pairwise_distances_argmin,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors

from src import config
from src.clustering.models import SituationClusterer
from src.clustering.stability import stability_scores
from src.utils import KEYS, get_logger, read_processed, save_json, save_table


def fill_noise(X, labels):
    """Give each noise point (-1) to the nearest cluster centre, FOR SCORING ONLY.

    Without this, DBSCAN would be scored only on its easy points while the other
    algorithms are scored on all points, which is not a fair comparison.
    """
    noise = labels < 0
    found = np.unique(labels[~noise])
    if not noise.any() or len(found) == 0:
        return labels
    centres = np.vstack([X[labels == c].mean(axis=0) for c in found])
    filled = labels.copy()
    filled[noise] = found[pairwise_distances_argmin(X[noise], centres)]
    return filled


def internal_metrics(X, labels, sample, seed):
    """Silhouette, Davies-Bouldin and Calinski-Harabasz on all points."""
    labels = fill_noise(X, np.asarray(labels))
    if len(np.unique(labels)) < 2 or len(X) <= len(np.unique(labels)):
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {
        "silhouette": float(silhouette_score(X, labels, sample_size=min(sample, len(X)), random_state=seed)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def dbscan_grid(X):
    """Choose eps values from the k-distance curve."""
    grid, curves = [], {}
    dims = X.shape[1]
    for min_samples in sorted({2 * dims, 4 * dims}):
        min_samples = int(min(min_samples, max(5, len(X) // 20)))
        distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
        kth = np.sort(distances[:, -1])
        curves[min_samples] = kth
        for q in (0.85, 0.92, 0.98):
            grid.append({"eps": float(np.quantile(kth, q)), "min_samples": min_samples})
    return [dict(t) for t in {tuple(sorted(g.items())) for g in grid}], curves


def choose(results: pd.DataFrame, settings: dict) -> pd.Series:
    """Apply the selection rule and return the winning row."""
    eligible = results[results["eligible"] & results["silhouette"].notna()]
    if eligible.empty:
        eligible = results[(results["n_clusters"] >= 2) & results["silhouette"].notna()]
    if eligible.empty:
        raise RuntimeError("No candidate produced at least two clusters.")
    stable = eligible[eligible["stability_ari"] >= settings["min_stability"]]
    pool = (stable if not stable.empty else eligible).copy()
    ranks = pd.DataFrame({
        "a": pool["silhouette"].rank(ascending=False),
        "b": pool["davies_bouldin"].rank(ascending=True),
        "c": pool["calinski_harabasz"].rank(ascending=False),
        "d": pool["stability_ari"].rank(ascending=False),
    })
    pool["average_rank"] = ranks.mean(axis=1)
    return pool.sort_values(["average_rank", "stability_ari"], ascending=[True, False]).iloc[0]


def run(cfg=None):
    cfg = cfg or config.load_config()
    settings = cfg["clustering"]
    seed = settings["random_state"]
    logger = get_logger("clustering")
    table = read_processed("clustering_features")
    builder = joblib.load(config.models_dir() / "feature_builder.joblib")
    X_all = builder.scale(table)
    train_mask = (table["split"] == "train").to_numpy()
    X = X_all[train_mask]
    week = ((table.loc[train_mask, "date"] - table["date"].min()).dt.days // 7).to_numpy()
    logger.info("Training clustering on %d rows x %d features", *X.shape)

    grid_db, curves = dbscan_grid(X)
    candidates = [(a, {"k": k}) for a in ("KMeans", "Agglomerative", "GaussianMixture") for k in settings["k_range"]]
    candidates += [("DBSCAN", p) for p in sorted(grid_db, key=lambda p: (p["min_samples"], p["eps"]))]

    rows, models, details = [], {}, {}
    for number, (algorithm, params) in enumerate(candidates):
        model = SituationClusterer(algorithm, params, seed, settings["agglomerative_sample"]).fit(X)
        labels = model.labels_
        noise = float(np.mean(labels < 0))
        shares = np.bincount(labels[labels >= 0]) / len(labels) if model.n_clusters_ else np.array([0.0])
        eligible = bool(model.n_clusters_ >= settings["min_clusters"]
                        and model.n_clusters_ <= max(settings["k_range"])
                        and shares.min() >= settings["min_cluster_share"] and noise <= settings["max_noise_share"])
        row = {"candidate": number, "algorithm": algorithm, "configuration": model.name,
               "n_clusters": model.n_clusters_, "smallest_cluster_share": float(shares.min()),
               "noise_share": noise, "eligible": eligible, "inertia": np.nan, "bic": np.nan,
               "stability_ari": np.nan, "stability_std": np.nan}
        row.update(internal_metrics(X, labels, settings["metric_sample"], seed))
        core = labels >= 0
        row["silhouette_without_noise"] = (internal_metrics(X[core], labels[core], settings["metric_sample"], seed)
                                           ["silhouette"])
        if algorithm == "KMeans":
            row["inertia"] = float(model.model_.inertia_)
        if algorithm == "GaussianMixture":
            row["bic"] = float(model.model_.bic(X))
        if eligible:
            scores = stability_scores(model, X, week, settings["stability_repeats"],
                                      settings["stability_fraction"], seed)
            row["stability_ari"] = scores["mean_ari"]
            row["stability_std"] = scores["std_ari"]
            details[number] = scores
        rows.append(row)
        models[number] = model
        logger.info("%s | clusters=%d silhouette=%.3f stability=%.3f", model.name, model.n_clusters_,
                    row["silhouette"], row["stability_ari"])
    results = pd.DataFrame(rows)
    winner = choose(results, settings)
    number = int(winner["candidate"])
    model = models[number]
    if number not in details:  # only possible when nothing was eligible
        details[number] = stability_scores(model, X, week, settings["stability_repeats"],
                                           settings["stability_fraction"], seed)
        results.loc[results["candidate"] == number, ["stability_ari", "stability_std"]] = (
            details[number]["mean_ari"], details[number]["std_ari"])
    results["selected"] = results["candidate"] == number

    # Best configuration of each algorithm, for a side-by-side comparison
    best_rows = []
    for algorithm, group in results.groupby("algorithm", sort=False):
        if algorithm == winner["algorithm"]:
            best_rows.append(results[results["selected"]].iloc[0])
        elif group["silhouette"].notna().any():
            best_rows.append(group.loc[choose(group, settings).name])
        else:
            best_rows.append(group.iloc[0])
    comparison = pd.DataFrame(best_rows)
    save_table(results, "clustering_all_candidates")
    save_table(comparison, "clustering_comparison")

    labels_all = model.predict(X_all)
    labels_all[train_mask] = model.labels_
    assignments = table[KEYS + ["split"]].copy()
    assignments["cluster"] = labels_all
    for _, row in comparison.iterrows():
        assignments[f"label_{row['algorithm']}"] = models[int(row["candidate"])].predict(X_all)
    pca = PCA(n_components=2, random_state=seed).fit(X)
    assignments[["pc1", "pc2"]] = pca.transform(X_all)
    assignments.to_csv(config.processed_dir() / "cluster_assignments.csv", index=False, float_format="%.5f")

    save_table(pd.DataFrame({"repeat": range(1, len(details[number]["ari"]) + 1),
                             "ari": details[number]["ari"]}), "stability_repeats")
    save_table(pd.DataFrame([{"min_samples": m, "quantile": q, "k_distance": float(np.quantile(c, q))}
                             for m, c in curves.items() for q in np.linspace(0, 1, 101)]), "dbscan_k_distance")
    loadings = pd.DataFrame(pca.components_.T, columns=["pc1_loading", "pc2_loading"])
    loadings.insert(0, "feature", builder.features_)
    save_table(loadings, "pca_loadings")

    joblib.dump(model, config.models_dir() / "cluster_model.joblib")
    joblib.dump(pca, config.models_dir() / "pca.joblib")
    chosen = results[results["selected"]].iloc[0]
    info = {"algorithm": model.algorithm, "configuration": model.name, "n_clusters": model.n_clusters_,
            "silhouette": chosen["silhouette"], "davies_bouldin": chosen["davies_bouldin"],
            "calinski_harabasz": chosen["calinski_harabasz"], "stability_ari": chosen["stability_ari"],
            "stability_std": chosen["stability_std"], "stability_pairwise_ari": details[number]["pairwise_ari"],
            "noise_share_train": chosen["noise_share"],
            "silhouette_test": internal_metrics(X_all[table["split"] == "test"],
                                                labels_all[table["split"] == "test"],
                                                settings["metric_sample"], seed)["silhouette"],
            "met_eligibility": bool(chosen["eligible"]),
            "met_stability_target": bool(chosen["stability_ari"] >= settings["min_stability"]),
            "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
            "features": builder.features_}
    save_json(info, config.models_dir() / "cluster_info.json")
    logger.info("SELECTED: %s", model.name)
    return info


if __name__ == "__main__":
    from src.clustering import train
    train.run()
