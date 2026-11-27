"""STEP 6 - Global fixed-weight blend (mandatory) and cluster-conditioned blend.

Weights use inverse error:  w(m) = 1 / (MAE(m) ^ power + tiny number), then
normalised to add to 1. Each weather variable has its own set of weights.

Global blend   : one weight set per variable, used in every situation.
Adaptive blend : one weight set per cluster, pulled ("shrunk") towards the global
                 weights when a cluster has few days:
                 w = a * w_cluster + (1 - a) * w_global,  a = days / (days + tau)

Settings (power, tau) are chosen on the validation period using weights learnt on
the training period. Final weights are then learnt on training + validation and
applied ONCE to the test period.

Command: python -m src.blending.blend
"""
import numpy as np
import pandas as pd

from src import config
from src.evaluation.metrics import basic_metrics, block_bootstrap_mean, block_ids, rain_scores
from src.utils import KEYS, SCALAR_VARIABLES, get_logger, load_json, read_processed, save_json, save_table

EPSILON = 1e-6


def inverse_error_weights(mae, power=1.0):
    """Weights from errors. Handles zero error and models with no data (NaN)."""
    mae = np.asarray(mae, dtype=float)
    ok = np.isfinite(mae)
    if not ok.any():
        return np.full(len(mae), 1.0 / len(mae))
    weights = np.zeros(len(mae))
    smallest = mae[ok].min()
    if smallest <= EPSILON:  # perfect model(s) share all the weight
        weights[ok & (mae <= EPSILON)] = 1.0
    else:  # dividing by the smallest error first avoids huge numbers
        weights[ok] = (smallest / mae[ok]) ** power
    return weights / weights.sum()


def weighted_blend(forecasts, weights):
    """Row-wise weighted average; missing forecasts are skipped and weights renormalised.

    forecasts: (n, models). weights: (models,) or (n, models).
    """
    forecasts = np.asarray(forecasts, dtype=float)
    weights = np.broadcast_to(np.asarray(weights, dtype=float), forecasts.shape)
    present = np.isfinite(forecasts)
    used = np.where(present, weights, 0.0)
    total = used.sum(axis=1)
    # if every available model has zero weight, fall back to a plain average
    fallback = (total <= 0) & present.any(axis=1)
    used = np.where(fallback[:, None], present.astype(float), used)
    total = used.sum(axis=1)
    result = np.sum(used * np.where(present, forecasts, 0.0), axis=1)
    return np.divide(result, total, out=np.full(len(total), np.nan), where=total > 0)


def mean_abs_error(F, y):
    error = np.abs(F - y[:, None])
    count = np.isfinite(error).sum(axis=0)
    return np.divide(np.nansum(error, axis=0), count, out=np.full(F.shape[1], np.nan), where=count > 0)


def cluster_weights(F, y, labels, dates, global_w, power, tau):
    """Return {cluster: weights}. Noise (-1) gets no own entry and uses `global_w`."""
    table = {}
    for cluster in np.unique(labels):
        if cluster < 0:
            continue
        mask = labels == cluster
        own = inverse_error_weights(mean_abs_error(F[mask], y[mask]), power)
        days = len(np.unique(dates[mask]))
        share = days / (days + tau) if days + tau > 0 else 0.0
        table[int(cluster)] = share * own + (1 - share) * global_w
    return table


def weight_matrix(labels, table, global_w):
    return np.vstack([table.get(int(c), global_w) for c in labels])


def variable_arrays(merged, variable, models):
    forecast = merged.pivot_table(index=KEYS, columns="model", values=f"{variable}_forecast").reindex(columns=models)
    info = merged.groupby(KEYS)[[f"{variable}_reference", "cluster", "split"]].first().loc[forecast.index]
    index = forecast.index.to_frame(index=False)
    return index, forecast.to_numpy(), info[f"{variable}_reference"].to_numpy(), info["cluster"].to_numpy(), info["split"].to_numpy()


def run(cfg=None):
    cfg = cfg or config.load_config()
    logger = get_logger("blending")
    models = list(cfg["models"])
    seed = cfg["clustering"]["random_state"]
    ev = cfg["evaluation"]
    assignments = read_processed("cluster_assignments")
    merged = read_processed("merged_weather_data").merge(assignments[KEYS + ["cluster", "split"]], on=KEYS)
    names = {int(k): v for k, v in
             load_json(config.models_dir() / "cluster_labels.json").items()}

    saved = {"models": models, "variables": {}}
    metric_rows, per_cluster_rows, weight_rows, comparison_rows, tuning_rows, rain_rows = [], [], [], [], [], []
    predictions = None
    for variable in SCALAR_VARIABLES:
        index, F, y, labels, split = variable_arrays(merged, variable, models)
        dates = index["date"].to_numpy()
        train, val, test = split == "train", split == "validation", split == "test"
        fit = train | val

        # 1) choose the power for the global blend on validation data
        scores = {}
        for power in cfg["blending"]["powers"]:
            w = inverse_error_weights(mean_abs_error(F[train], y[train]), power)
            scores[power] = basic_metrics(weighted_blend(F[val], w), y[val])["mae"]
            tuning_rows.append({"variable": variable, "method": "global", "power": power, "tau": np.nan,
                                "validation_mae": scores[power]})
        power = min(scores, key=scores.get)
        # 2) choose power and shrinkage for the adaptive blend on validation data
        options = {}
        for p in cfg["blending"]["powers"]:
            base = inverse_error_weights(mean_abs_error(F[train], y[train]), p)
            for tau in cfg["blending"]["shrinkage_days"]:
                table = cluster_weights(F[train], y[train], labels[train], dates[train], base, p, tau)
                mae = basic_metrics(weighted_blend(F[val], weight_matrix(labels[val], table, base)), y[val])["mae"]
                options[(p, tau)] = mae
                tuning_rows.append({"variable": variable, "method": "adaptive", "power": p, "tau": tau,
                                    "validation_mae": mae})
        adaptive_power, tau = min(options, key=options.get)

        # 3) final weights from train + validation
        fit_mae = mean_abs_error(F[fit], y[fit])
        global_w = inverse_error_weights(fit_mae, power)
        adaptive_global = inverse_error_weights(fit_mae, adaptive_power)
        table = cluster_weights(F[fit], y[fit], labels[fit], dates[fit], adaptive_global, adaptive_power, tau)
        best_single = int(np.nanargmin(fit_mae))  # chosen without looking at the test period

        blends = {model: F[:, i] for i, model in enumerate(models)}
        blends["Equal-weight blend"] = weighted_blend(F, np.full(len(models), 1 / len(models)))
        blends["Global blend"] = weighted_blend(F, global_w)
        blends["Adaptive blend"] = weighted_blend(F, weight_matrix(labels, table, adaptive_global))

        for method, values in blends.items():
            metric_rows.append({"variable": variable, "method": method, **basic_metrics(values[test], y[test])})
            for cluster in np.unique(labels[test]):
                mask = test & (labels == cluster)
                per_cluster_rows.append({"variable": variable, "cluster": int(cluster), "label": names[int(cluster)],
                                         "method": method, **basic_metrics(values[mask], y[mask])})
            if variable == "rainfall":
                for threshold in (ev["rain_threshold_mm"], ev["heavy_rain_threshold_mm"]):
                    rain_rows.append({"method": method, "threshold_mm": threshold,
                                      **rain_scores(values[test], y[test], threshold)})

        blocks = block_ids(index["date"], ev["block_days"])[test]
        pairs = [("Adaptive blend", "Global blend"), ("Global blend", models[best_single]),
                 ("Global blend", "Equal-weight blend")]
        for first, second in pairs:
            difference = np.abs(blends[first][test] - y[test]) - np.abs(blends[second][test] - y[test])
            mean, low, high = block_bootstrap_mean(difference, blocks, ev["bootstrap"], seed)
            reference_mae = basic_metrics(blends[second][test], y[test])["mae"]
            verdict = ("significantly better" if np.isfinite(high) and high < 0 else
                       "significantly worse" if np.isfinite(low) and low > 0 else "no clear difference")
            comparison_rows.append({"variable": variable, "method": first, "compared_with": second,
                                    "mae_difference": mean, "ci_low": low, "ci_high": high,
                                    "improvement_percent": -100 * mean / reference_mae if reference_mae else 0.0,
                                    "verdict": verdict})

        for model, value in zip(models, global_w):
            weight_rows.append({"variable": variable, "method": "global", "cluster": -99, "label": "All situations",
                                "model": model, "weight": value})
        for cluster, weights in sorted(table.items()):
            for model, value in zip(models, weights):
                weight_rows.append({"variable": variable, "method": "adaptive", "cluster": cluster,
                                    "label": names[cluster], "model": model, "weight": value})
        saved["variables"][variable] = {
            "global_power": power, "adaptive_power": adaptive_power, "tau_days": tau,
            "global_weights": global_w.tolist(), "adaptive_fallback": adaptive_global.tolist(),
            "cluster_weights": {str(k): v.tolist() for k, v in table.items()},
            "best_single_model": models[best_single]}

        frame = index.copy()
        frame["split"], frame["cluster"] = split, labels
        frame["variable"] = variable
        frame["reference"] = y
        for method, values in blends.items():
            frame[method] = values
        predictions = frame if predictions is None else pd.concat([predictions, frame], ignore_index=True)
        logger.info("%s: global weights %s", variable, dict(zip(models, global_w.round(3))))

    save_json(saved, config.models_dir() / "blend_weights.json")
    for name, rows in [("blend_metrics_test", metric_rows), ("blend_metrics_by_cluster_test", per_cluster_rows),
                       ("blend_weights", weight_rows), ("blend_comparison_test", comparison_rows),
                       ("blend_tuning_validation", tuning_rows), ("blend_rain_events_test", rain_rows)]:
        save_table(pd.DataFrame(rows), name)
    predictions[predictions["split"] == "test"].to_csv(
        config.processed_dir() / "blend_predictions_test.csv", index=False, float_format="%.4f")
    return saved


if __name__ == "__main__":
    run()
