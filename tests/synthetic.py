"""Artificial data in the same shape as the API responses. FOR TESTING ONLY.

The numbers are random. They must never appear in a report as results, so the
config used with them is labelled data_source: synthetic-test.
"""
import gzip
import json

import numpy as np
import pandas as pd
import yaml

from src import config
from src.data_collection.downloader import hourly_names, planned_downloads
from src.preprocessing.preprocess import EXPECTED_UNITS, RENAME


def small_config():
    cfg = config.load_config(config.CODE_ROOT / "config" / "config.yaml")
    cfg["data_source"] = "synthetic-test"
    cfg["period"] = {"start": "2024-04-01", "end": "2025-09-30"}
    cfg["splits"] = {"train_end": "2025-03-31", "validation_end": "2025-06-30"}
    cfg["locations"] = cfg["locations"][::3]
    cfg["clustering"].update(k_range=[2, 3, 4], stability_repeats=4, agglomerative_sample=800, metric_sample=800)
    cfg["evaluation"].update(permutations=60, bootstrap=60)
    return cfg


def truth(location, times):
    rng = np.random.default_rng(int(location["latitude"] * 100))
    n = len(times)
    day = times.dayofyear.to_numpy()
    regime = np.repeat(rng.integers(0, 3, n // 120 + 1), 120)[:n]  # five-day spells
    season = np.sin(2 * np.pi * (day - 100) / 365)
    hour = np.sin(2 * np.pi * (times.hour.to_numpy() - 8) / 24)
    values = {
        "temperature_2m": 25 + 6 * season + 5 * hour + 4 * (regime == 0) + rng.normal(0, 1, n),
        "relative_humidity_2m": np.clip(55 + 28 * (regime == 1) - 20 * (regime == 0) - 8 * hour + rng.normal(0, 5, n), 5, 100),
        "precipitation": np.where(regime == 1, rng.gamma(0.5, 1.2, n), 0.0),
        "wind_speed_10m": np.abs(2.5 + 3 * (regime == 2) + rng.normal(0, 0.8, n)),
        "wind_direction_10m": (90 * regime + rng.normal(0, 20, n)) % 360,
        "surface_pressure": 1000 - 6 * season - 4 * (regime == 1) + rng.normal(0, 1, n),
        "cloud_cover": np.clip(25 + 60 * (regime == 1) + rng.normal(0, 12, n), 0, 100),
    }
    return values, regime


def fake_response(cfg, job):
    times = pd.date_range(job["start"], f"{job['end']} 23:00", freq="h")
    full = pd.date_range(cfg["period"]["start"], f"{cfg['period']['end']} 23:00", freq="h")
    values, regime = truth(job["location"], full)
    index = full.get_indexer(times)
    hourly = {"time": times.strftime("%Y-%m-%dT%H:%M").tolist()}
    units = {"time": "iso8601"}
    seed = abs(hash_text(job["model"] + job["location"]["name"] + job["start"]))
    rng = np.random.default_rng(seed)
    for column in hourly_names(cfg, job["kind"]):
        base = column.split("_previous_day")[0]
        series = values[base][index].copy()
        if job["kind"] == "forecast":
            lead = int(column.rsplit("day", 1)[1])
            model = list(cfg["models"]).index(job["model"])
            # each model is made noisier in one artificial regime
            noise = (0.6 + 1.4 * (regime[index] == model)) * (0.7 + 0.3 * lead)
            scale = {"temperature_2m": 0.8, "relative_humidity_2m": 4, "precipitation": 0.15, "wind_speed_10m": 0.5,
                     "wind_direction_10m": 12, "surface_pressure": 0.7, "cloud_cover": 8}[base]
            series = series + rng.normal(0, scale, len(series)) * noise
            if base == "wind_direction_10m":
                series %= 360
            elif base in ("relative_humidity_2m", "cloud_cover"):
                series = np.clip(series, 0, 100)
            elif base in ("precipitation", "wind_speed_10m"):
                series = np.clip(series, 0, None)
        hourly[column] = np.round(series, 3).tolist()
        units[column] = EXPECTED_UNITS[RENAME[base]]
    return {"latitude": job["location"]["latitude"], "longitude": job["location"]["longitude"],
            "elevation": 100.0, "hourly_units": units, "hourly": hourly}


def hash_text(text):
    return sum((i + 1) * ord(c) for i, c in enumerate(text))


def write_raw_files(cfg):
    for job in planned_downloads(cfg):
        record = {"retrieved_at_utc": "2000-01-01T00:00:00+00:00", "url": "synthetic://test",
                  "params": {"start_date": job["start"], "end_date": job["end"]}, "model_name": job["model"],
                  "location": job["location"], "response": fake_response(cfg, job)}
        job["path"].parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(job["path"], "wt", encoding="utf-8") as handle:
            json.dump(record, handle)


def build_demo_project(folder):
    """Create config + raw files in `folder`. Caller sets FBG_ROOT and FBG_CONFIG."""
    cfg = small_config()
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_raw_files(cfg)
    return cfg
