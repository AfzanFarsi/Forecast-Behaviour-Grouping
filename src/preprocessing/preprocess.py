"""STEP 2 - Clean the raw JSON files and build daily CSV datasets.

Input : data/raw/**.json.gz
Output: data/processed/{forecasts, reference_weather, merged_weather_data,
        model_skill_data}.csv and quality tables in reports/tables/

Command: python -m src.preprocessing.preprocess
"""
import gzip
import json

import numpy as np
import pandas as pd

from src import config
from src.utils import KEYS, SCALAR_VARIABLES, get_logger, save_json, save_table

RENAME = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity",
          "precipitation": "rainfall", "wind_speed_10m": "wind_speed",
          "wind_direction_10m": "wind_direction", "surface_pressure": "pressure",
          "cloud_cover": "cloud_cover"}
EXPECTED_UNITS = {"temperature": "°C", "humidity": "%", "rainfall": "mm", "wind_speed": "m/s",
                  "wind_direction": "°", "pressure": "hPa", "cloud_cover": "%"}
# Physically possible ranges. Values outside are treated as errors (set to missing).
VALID_RANGE = {"temperature": (-60, 60), "humidity": (0, 100), "rainfall": (0, 500),
               "wind_speed": (0, 100), "wind_direction": (0, 360), "pressure": (400, 1100),
               "cloud_cover": (0, 100)}
HOURLY = list(EXPECTED_UNITS)


def parse_record(record: dict, lead_days) -> pd.DataFrame:
    """Turn one raw API response into a tidy hourly table."""
    response = record["response"]
    hourly, units = response["hourly"], response.get("hourly_units", {})
    is_reference = record["model_name"] == "ERA5"
    frames = []
    for lead in ([0] if is_reference else lead_days):
        data = {"time": pd.to_datetime(hourly["time"])}
        for api_name, name in RENAME.items():
            column = api_name if is_reference else f"{api_name}_previous_day{lead}"
            if column in units and units[column] != EXPECTED_UNITS[name]:
                raise ValueError(f"Unexpected unit for {column}: {units[column]} "
                                 f"(expected {EXPECTED_UNITS[name]})")
            values = hourly.get(column, [None] * len(data["time"]))
            data[name] = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy()
        frame = pd.DataFrame(data)
        frame["location"] = record["location"]["name"]
        frame["model"] = record["model_name"]
        frame["lead_day"] = lead
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def apply_range_checks(frame: pd.DataFrame):
    """Replace impossible values with NaN and count them."""
    frame = frame.copy()
    counts = {}
    for name, (low, high) in VALID_RANGE.items():
        bad = frame[name].notna() & ~frame[name].between(low, high)
        counts[name] = int(bad.sum())
        frame.loc[bad, name] = np.nan
    return frame, counts


def to_daily(hourly: pd.DataFrame, min_hours: int) -> pd.DataFrame:
    """Aggregate hourly values to one row per location, model, lead and day.

    A daily mean needs `min_hours` valid hours; a rain total needs all 24 hours,
    because a missing hour would silently reduce the total.
    """
    frame = hourly.copy()
    frame["date"] = frame["time"].dt.normalize()
    radians = np.deg2rad(frame["wind_direction"])
    # meteorological convention: direction is where the wind comes FROM
    frame["wind_u"] = -frame["wind_speed"] * np.sin(radians)
    frame["wind_v"] = -frame["wind_speed"] * np.cos(radians)
    grouped = frame.groupby(["location", "model", "lead_day", "date"], sort=True)
    spec = {
        "temperature": ("temperature", "mean"), "temperature_min": ("temperature", "min"),
        "temperature_max": ("temperature", "max"), "humidity": ("humidity", "mean"),
        "rainfall": ("rainfall", "sum"), "wind_speed": ("wind_speed", "mean"),
        "wind_speed_max": ("wind_speed", "max"), "wind_u": ("wind_u", "mean"),
        "wind_v": ("wind_v", "mean"), "pressure": ("pressure", "mean"),
        "cloud_cover": ("cloud_cover", "mean"),
    }
    daily = grouped.agg(**spec)
    valid = grouped[HOURLY + ["wind_u"]].count()
    for column, (source, _) in spec.items():
        source = "wind_u" if column in ("wind_u", "wind_v") else source
        needed = 24 if column == "rainfall" else min_hours
        daily.loc[valid[source] < needed, column] = np.nan
    daily["wind_direction"] = np.rad2deg(np.arctan2(-daily["wind_u"], -daily["wind_v"])) % 360
    return daily.reset_index()


def angle_difference(a, b):
    """Signed smallest difference between two directions, in degrees (-180..180)."""
    return (np.asarray(a) - np.asarray(b) + 180) % 360 - 180


def build_skill_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Forecast minus reference for every row (positive = forecast too high)."""
    skill = merged[KEYS + ["region", "model"]].copy()
    for name in SCALAR_VARIABLES:
        skill[f"error_{name}"] = merged[f"{name}_forecast"] - merged[f"{name}_reference"]
        skill[f"abs_error_{name}"] = skill[f"error_{name}"].abs()
    direction = angle_difference(merged["wind_direction_forecast"], merged["wind_direction_reference"])
    # direction is meaningless in calm air, so it is only scored above 1 m/s
    direction = np.where(merged["wind_speed_reference"] > 1.0, direction, np.nan)
    skill["error_wind_direction"] = direction
    skill["abs_error_wind_direction"] = np.abs(direction)
    return skill


def run(cfg=None):
    cfg = cfg or config.load_config()
    logger = get_logger("preprocess")
    files = sorted(config.raw_dir().rglob("*.json.gz"))
    if not files:
        raise FileNotFoundError("No raw files found. Run: python -m src.data_collection.downloader")

    wanted_models = set(cfg["models"]) | {"ERA5"}
    wanted_places = {loc["name"] for loc in cfg["locations"]}
    frames, retrievals = [], []
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            record = json.load(handle)
        if record["model_name"] not in wanted_models or record["location"]["name"] not in wanted_places:
            continue
        frames.append(parse_record(record, cfg["lead_days"]))
        grid = record["response"]
        retrievals.append({"model": record["model_name"], "location": record["location"]["name"],
                           "url": record["url"], "retrieved_at_utc": record["retrieved_at_utc"],
                           "start": record["params"]["start_date"], "end": record["params"]["end_date"],
                           "grid_latitude": grid.get("latitude"), "grid_longitude": grid.get("longitude"),
                           "elevation_m": grid.get("elevation")})
    hourly = pd.concat(frames, ignore_index=True)
    start = pd.Timestamp(cfg["period"]["start"])
    stop = pd.Timestamp(cfg["period"]["end"]) + pd.Timedelta(days=1)
    hourly = hourly[(hourly["time"] >= start) & (hourly["time"] < stop)]

    before = len(hourly)
    hourly = hourly.drop_duplicates(["location", "model", "lead_day", "time"], keep="last")
    duplicates = before - len(hourly)
    hourly, range_counts = apply_range_checks(hourly)
    logger.info("Hourly rows: %d (removed %d duplicates)", len(hourly), duplicates)

    missing = (hourly.groupby("model")[HOURLY].apply(lambda g: g.isna().mean() * 100)
               .reset_index().melt("model", var_name="variable", value_name="missing_percent"))
    save_table(missing.round(3), "missing_values_hourly")
    save_table(pd.DataFrame({"variable": list(range_counts), "out_of_range_removed": list(range_counts.values())}),
               "range_checks")

    daily = to_daily(hourly, cfg["preprocessing"]["min_valid_hours"])
    value_columns = [c for c in daily.columns if c not in ("location", "model", "lead_day", "date")]
    places = pd.DataFrame(cfg["locations"])[["name", "region", "latitude", "longitude"]]
    places = places.rename(columns={"name": "location"})

    reference = daily[daily["model"] == "ERA5"].drop(columns=["model", "lead_day"])
    reference = reference.dropna(subset=value_columns).merge(places, on="location")
    forecasts = daily[daily["model"] != "ERA5"].dropna(subset=value_columns)

    # Common sample: keep a (location, date, lead) only if EVERY model is complete,
    # so all models are compared on exactly the same cases.
    n_models = len(cfg["models"])
    possible = daily[daily["model"] != "ERA5"][KEYS].drop_duplicates().shape[0]
    complete = forecasts.groupby(KEYS)["model"].transform("nunique") == n_models
    forecasts = forecasts[complete].merge(reference[["location", "date"]], on=["location", "date"])
    if forecasts.empty:
        raise ValueError("No common forecast/reference records. Check the availability report "
                         "(downloader --check) and the missing-value table.")
    forecasts = forecasts.merge(places, on="location").sort_values(KEYS + ["model"])

    merged = forecasts.merge(reference[["location", "date"] + value_columns], on=["location", "date"],
                             suffixes=("_forecast", "_reference"), validate="many_to_one")
    skill = build_skill_table(merged)

    outliers = []
    for name in SCALAR_VARIABLES:
        values = reference[name]
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        flagged = (values < q1 - 1.5 * spread) | (values > q3 + 1.5 * spread)
        outliers.append({"variable": name, "reference_outliers_iqr": int(flagged.sum()),
                         "percent": round(100 * flagged.mean(), 2), "min": round(values.min(), 2),
                         "max": round(values.max(), 2), "action": "kept (real extremes); clipped only in clustering features"})
    save_table(pd.DataFrame(outliers), "outlier_analysis")

    out = config.processed_dir()
    for name, frame in [("forecasts", forecasts), ("reference_weather", reference),
                        ("merged_weather_data", merged), ("model_skill_data", skill)]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.4f")
        logger.info("Saved %s.csv (%d rows)", name, len(frame))
    pd.DataFrame(retrievals).to_csv(config.folder("data", "external") / "data_provenance.csv", index=False)

    kept = forecasts[KEYS].drop_duplicates().shape[0]
    summary = {"data_source": cfg["data_source"], "hourly_rows": int(len(hourly)),
               "duplicates_removed": int(duplicates), "cases_possible": int(possible),
               "cases_kept": int(kept), "cases_dropped_incomplete": int(possible - kept),
               "locations": int(forecasts["location"].nunique()),
               "dates": int(forecasts["date"].nunique()),
               "first_date": str(forecasts["date"].min().date()),
               "last_date": str(forecasts["date"].max().date()),
               "first_retrieval": min(r["retrieved_at_utc"] for r in retrievals),
               "last_retrieval": max(r["retrieved_at_utc"] for r in retrievals),
               "models": list(cfg["models"])}
    save_json(summary, config.processed_dir() / "data_summary.json")
    logger.info("Common cases kept: %d of %d", kept, possible)
    return summary


if __name__ == "__main__":
    run()
