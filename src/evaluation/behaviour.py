"""STEP 5 - Profile the clusters and measure how model skill differs between them.

Between-cluster skill separation (main measure), for one weather variable:

    r(k,m) = MAE(k,m) / average over models of MAE(k,.)     relative error
    r(m)   = the same ratio using all cases
    BSS    = sqrt( sum_k p(k) * mean_m ( r(k,m) - r(m) )^2 )

p(k) is the share of cases in cluster k. BSS = 0 means the models keep the same
relative strengths everywhere. BSS = 0.05 means a model's error relative to the
model average typically shifts by about 5 percentage points between clusters.

Significance: weekly blocks of cluster labels are shuffled in time (locations and
lead days stay together). The p-value is the share of shuffles with BSS at least
as large as the real one.

A second measure, eta squared, says how much of the variation in forecast
difficulty (average error over models) lies between clusters.

Command: python -m src.evaluation.behaviour
"""
import numpy as np
import pandas as pd

from src import config
from src.evaluation.metrics import (basic_metrics, block_bootstrap_mean, block_ids, holm_adjust, rain_scores)
from src.utils import KEYS, SCALAR_VARIABLES, get_logger, read_processed, save_json, save_table


def skill_separation(errors, labels):
    """BSS and eta squared. errors: (cases, models) absolute errors; labels: (cases,)."""
    keep = (labels >= 0) & np.isfinite(errors).all(axis=1)
    errors, labels = errors[keep], labels[keep]
    if len(labels) == 0:
        return np.nan, np.nan
    _, index = np.unique(labels, return_inverse=True)
    counts = np.bincount(index)
    sums = np.column_stack([np.bincount(index, weights=errors[:, m]) for m in range(errors.shape[1])])
    mae = sums / counts[:, None]
    overall = errors.mean(axis=0)
    if overall.mean() == 0:
        return 0.0, 0.0
    average = mae.mean(axis=1, keepdims=True)
    relative = np.divide(mae, average, out=np.ones_like(mae), where=average > 0)
    deviation = relative - overall / overall.mean()
    bss = float(np.sqrt(np.sum(counts / counts.sum() * np.mean(deviation ** 2, axis=1))))
    difficulty = errors.mean(axis=1)
    total = np.sum((difficulty - difficulty.mean()) ** 2)
    between = np.sum(counts * (average[:, 0] - difficulty.mean()) ** 2)
    return bss, float(between / total) if total > 0 else 0.0


def permutation_test(cases, errors, labels, block_days, n_perm, seed):
    """Shuffle whole blocks of dates, keeping location and lead structure."""
    dates = ((cases["date"] - cases["date"].min()).dt.days).to_numpy()
    place = pd.factorize(cases["location"])[0]
    lead = pd.factorize(cases["lead_day"])[0]
    n_blocks = (dates.max() + 1) // block_days
    n_days = n_blocks * block_days
    inside = dates < n_days  # drop the incomplete last block from the test
    cube = np.full((n_days, place.max() + 1, lead.max() + 1), -1, dtype=int)
    cube[dates[inside], place[inside], lead[inside]] = labels[inside]
    d, p, l = dates[inside], place[inside], lead[inside]
    errors = errors[inside]
    observed = skill_separation(errors, labels[inside])[0]
    if n_blocks < 3 or not np.isfinite(observed):
        return observed, np.nan, np.nan
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        order = (rng.permutation(n_blocks)[:, None] * block_days + np.arange(block_days)).ravel()
        null[i] = skill_separation(errors, cube[order][d, p, l])[0]
    null = null[np.isfinite(null)]
    p_value = (1 + np.sum(null >= observed)) / (1 + len(null))
    return observed, float(p_value), float(np.mean(null))


def describe_clusters(table: pd.DataFrame) -> dict:
    """Build a readable name for each cluster from its actual average weather."""
    base = table[table["cluster"] >= 0]
    scale = base[["temperature", "humidity", "wind_speed", "cloud_cover"]].std().replace(0, 1)
    centre = base[["temperature", "humidity", "wind_speed", "cloud_cover"]].mean()
    names, used = {}, {}
    for cluster, group in base.groupby("cluster"):
        mean = group[["temperature", "humidity", "wind_speed", "cloud_cover", "rainfall"]].mean()
        z = (mean[centre.index] - centre) / scale
        heat = ("Hot" if mean["temperature"] >= 28 else "Cold" if mean["temperature"] < 15
                else "Cool" if mean["temperature"] < 21 else "Warm")
        if mean["rainfall"] >= 15.6:
            main = "Heavy Rainfall"
        elif mean["rainfall"] >= 2.5:
            main = "Rainy"
        elif mean["humidity"] >= 70:
            main = "Humid and Cloudy" if mean["cloud_cover"] >= 50 else "Humid"
        elif mean["humidity"] < 50:
            main = "Dry"
        else:
            main = "Cloudy" if mean["cloud_cover"] >= 60 else "Moderate Humidity"
        extra = ""
        if z["wind_speed"] >= 0.75:
            extra = ", Windy"
        elif z["wind_speed"] <= -0.6:
            extra = ", Light Wind"
        name = f"{heat}, {main}{extra}"
        if name in used.values():
            name = f"{name} ({group['season'].mode().iat[0]})"
        suffix, candidate = 2, name
        while candidate in used.values():
            candidate = f"{name} #{suffix}"
            suffix += 1
        used[cluster] = candidate
        names[int(cluster)] = candidate
    names[-1] = "Unusual / Noise"
    return names


def profile_tables(table: pd.DataFrame, names: dict):
    columns = ["temperature", "temperature_anomaly", "humidity", "rainfall", "wind_speed",
               "pressure", "pressure_anomaly", "cloud_cover", "lead_day"]
    profile = table.groupby("cluster")[columns].mean()
    profile.insert(0, "records", table.groupby("cluster").size())
    profile.insert(1, "percent", 100 * profile["records"] / len(table))
    profile.insert(0, "label", [names[int(c)] for c in profile.index])
    shares = {}
    for column in ("region", "season"):
        share = pd.crosstab(table["cluster"], table[column], normalize="index") * 100
        share.insert(0, "label", [names[int(c)] for c in share.index])
        shares[column] = share.reset_index()
    return profile.reset_index(), shares


def skill_tables(merged, cfg, names):
    """MAE, RMSE, bias, correlation per split x cluster x model x variable."""
    rows, rain = [], []
    for split in ("train", "validation", "test"):
        part = merged[merged["split"] == split]
        groups = [(-99, part)] + [(int(c), g) for c, g in part.groupby("cluster")]
        for cluster, group in groups:
            label = "All situations" if cluster == -99 else names[cluster]
            for model, rows_m in group.groupby("model"):
                common = {"split": split, "cluster": cluster, "label": label, "model": model,
                          "dates": int(rows_m["date"].nunique())}
                for variable in SCALAR_VARIABLES:
                    rows.append({**common, "variable": variable,
                                 **basic_metrics(rows_m[f"{variable}_forecast"], rows_m[f"{variable}_reference"])})
                circular = rows_m["error_wind_direction"].dropna()
                rows.append({**common, "variable": "wind_direction", "n": len(circular),
                             "mae": circular.abs().mean(), "rmse": np.sqrt((circular ** 2).mean()),
                             "bias": np.rad2deg(np.angle(np.exp(1j * np.deg2rad(circular)).mean())) if len(circular) else np.nan,
                             "correlation": np.nan})
                for threshold in (cfg["evaluation"]["rain_threshold_mm"], cfg["evaluation"]["heavy_rain_threshold_mm"]):
                    rain.append({**common, "threshold_mm": threshold,
                                 **rain_scores(rows_m["rainfall_forecast"], rows_m["rainfall_reference"], threshold)})
    return pd.DataFrame(rows), pd.DataFrame(rain)


def error_matrix(merged, variable, models):
    wide = merged.pivot_table(index=KEYS + ["cluster"], columns="model", values=f"abs_error_{variable}")
    wide = wide.reindex(columns=models).reset_index()
    return wide[KEYS + ["cluster"]], wide[models].to_numpy()


def run(cfg=None):
    cfg = cfg or config.load_config()
    settings = cfg["evaluation"]
    seed = cfg["clustering"]["random_state"]
    logger = get_logger("behaviour")
    models = list(cfg["models"])
    table = read_processed("clustering_features")
    assignments = read_processed("cluster_assignments")
    table = table.merge(assignments[KEYS + ["cluster"]], on=KEYS, validate="one_to_one")
    names = describe_clusters(table[table["split"] == "train"])
    for cluster in table["cluster"].unique():
        names.setdefault(int(cluster), f"Cluster {cluster}")
    save_json({str(k): v for k, v in names.items()}, config.models_dir() / "cluster_labels.json")

    profile, shares = profile_tables(table, names)
    save_table(profile.round(3), "cluster_profiles")
    save_table(shares["region"].round(2), "cluster_region_distribution")
    save_table(shares["season"].round(2), "cluster_season_distribution")

    merged = read_processed("merged_weather_data")
    skill_data = read_processed("model_skill_data").drop(columns="region")
    merged = merged.merge(skill_data, on=KEYS + ["model"], validate="one_to_one")
    merged = merged.merge(table[KEYS + ["cluster", "split"]], on=KEYS, validate="many_to_one")
    skill, rain = skill_tables(merged, cfg, names)
    save_table(skill, "cluster_model_skill")
    save_table(rain, "rain_event_skill")

    # Wide "cluster versus model" MAE table for the test period
    test = skill[(skill["split"] == "test") & (skill["cluster"] != -99)]
    wide = test.pivot_table(index=["cluster", "label", "variable"], columns="model", values="mae").reset_index()
    save_table(wide, "cluster_vs_model_mae_test")

    separation, ranking = [], []
    for split in ("train", "test"):
        part = merged[merged["split"] == split]
        results = []
        for variable in SCALAR_VARIABLES:
            cases, errors = error_matrix(part, variable, models)
            labels = cases["cluster"].to_numpy()
            bss, eta = skill_separation(errors, labels)
            _, p_value, null_mean = permutation_test(cases, errors, labels, settings["block_days"],
                                                     settings["permutations"], seed)
            results.append({"split": split, "variable": variable, "skill_separation": bss,
                            "shuffled_mean": null_mean, "p_value": p_value, "eta_squared_difficulty": eta})
            logger.info("%s %s: BSS=%.4f p=%.4f", split, variable, bss, p_value)
        adjusted = holm_adjust([r["p_value"] if np.isfinite(r["p_value"]) else 1.0 for r in results])
        for row, value in zip(results, adjusted):
            row["p_value_holm"] = float(value)
            row["significant_5pct"] = bool(value < 0.05)
        separation += results

    # Which model is best in each cluster, and is the lead over the runner-up reliable?
    for split in ("train", "test"):
        part = merged[merged["split"] == split]
        for variable in SCALAR_VARIABLES:
            cases, errors = error_matrix(part, variable, models)
            for cluster in sorted(cases["cluster"].unique()):
                mask = (cases["cluster"] == cluster).to_numpy()
                mae = np.nanmean(errors[mask], axis=0)
                first, second = np.argsort(mae)[:2]
                difference = errors[mask, second] - errors[mask, first]
                mean, low, high = block_bootstrap_mean(difference, block_ids(cases["date"], settings["block_days"])[mask],
                                                       settings["bootstrap"], seed)
                ranking.append({"split": split, "variable": variable, "cluster": int(cluster),
                                "label": names[int(cluster)], "best_model": models[first],
                                "second_model": models[second], "mae_advantage": mean, "ci_low": low,
                                "ci_high": high, "clear_winner": bool(np.isfinite(low) and low > 0),
                                "cases": int(mask.sum()), "dates": int(cases.loc[mask, "date"].nunique())})
    save_table(pd.DataFrame(separation), "skill_separation")
    save_table(pd.DataFrame(ranking), "best_model_by_cluster")
    return names


if __name__ == "__main__":
    run()
