"""Forecast verification metrics and block resampling helpers."""
import numpy as np


def basic_metrics(forecast, reference) -> dict:
    """MAE, RMSE, bias (forecast - reference) and Pearson correlation."""
    forecast = np.asarray(forecast, dtype=float)
    reference = np.asarray(reference, dtype=float)
    ok = np.isfinite(forecast) & np.isfinite(reference)
    forecast, reference = forecast[ok], reference[ok]
    if len(forecast) == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "correlation": np.nan}
    error = forecast - reference
    varied = len(forecast) > 1 and np.std(forecast) > 0 and np.std(reference) > 0
    return {"n": int(len(error)), "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "bias": float(np.mean(error)),
            "correlation": float(np.corrcoef(forecast, reference)[0, 1]) if varied else np.nan}


def rain_scores(forecast, reference, threshold) -> dict:
    """Yes/no skill for rain at or above a threshold.

    POD = hits / observed events, FAR = false alarms / forecast events,
    CSI = hits / (hits + misses + false alarms).
    """
    f = np.asarray(forecast, dtype=float) >= threshold
    o = np.asarray(reference, dtype=float) >= threshold
    hits = int(np.sum(f & o))
    misses = int(np.sum(~f & o))
    false = int(np.sum(f & ~o))
    return {"events": hits + misses,
            "pod": hits / (hits + misses) if hits + misses else np.nan,
            "far": false / (hits + false) if hits + false else np.nan,
            "csi": hits / (hits + misses + false) if hits + misses + false else np.nan}


def block_ids(dates, block_days):
    """Number consecutive blocks of days (all locations and leads share a block)."""
    days = (dates - dates.min()).dt.days.to_numpy()
    return days // block_days


def block_bootstrap_mean(values, blocks, n_boot, seed):
    """Mean of `values` with a 95% interval from resampling whole date blocks."""
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    values, blocks = values[ok], np.asarray(blocks)[ok]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    _, index = np.unique(blocks, return_inverse=True)
    totals = np.bincount(index, weights=values)
    counts = np.bincount(index)
    if len(totals) < 2:
        return float(values.mean()), np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(totals), size=(n_boot, len(totals)))
    means = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def holm_adjust(p_values):
    """Holm correction for testing several variables at once."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted
