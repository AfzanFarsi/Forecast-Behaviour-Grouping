"""Prediction pipeline: forecasts -> features -> weather situation -> blended forecast.

Command:
  python -m src.inference --location "Mumbai" --date 2026-07-15 --lead 1
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from src import config
from src.blending.blend import weighted_blend
from src.utils import SCALAR_VARIABLES, VARIABLE_INFO, load_json, read_processed


def load_artifacts():
    folder = config.models_dir()
    needed = ["feature_builder.joblib", "cluster_model.joblib", "blend_weights.json", "cluster_labels.json"]
    missing = [n for n in needed if not (folder / n).exists()]
    if missing:
        raise FileNotFoundError(f"Model files not found: {missing}. Run: python run_pipeline.py")
    return {"builder": joblib.load(folder / needed[0]), "clusterer": joblib.load(folder / needed[1]),
            "weights": load_json(folder / needed[2]), "labels": load_json(folder / needed[3])}


def predict(forecasts: pd.DataFrame, artifacts=None) -> pd.DataFrame:
    """forecasts: one row per model for one or more (location, date, lead_day) cases.

    Needs no reference data, so it works for new forecasts too. All configured
    models should be supplied; if one is missing, weights are renormalised.
    """
    artifacts = artifacts or load_artifacts()
    forecasts = forecasts.copy()
    forecasts["date"] = pd.to_datetime(forecasts["date"])
    table = artifacts["builder"].table(forecasts)
    clusters = artifacts["clusterer"].predict(artifacts["builder"].scale(table))
    models = artifacts["weights"]["models"]
    rows = []
    for (_, case), cluster in zip(table.iterrows(), clusters):
        match = forecasts[(forecasts["location"] == case["location"]) & (forecasts["date"] == case["date"])
                          & (forecasts["lead_day"] == case["lead_day"])].set_index("model").reindex(models)
        for variable in SCALAR_VARIABLES:
            info = artifacts["weights"]["variables"][variable]
            values = match[variable].to_numpy(dtype=float)[None, :]
            adaptive_w = info["cluster_weights"].get(str(int(cluster)), info["adaptive_fallback"])
            row = {"location": case["location"], "date": case["date"].date(), "lead_day": int(case["lead_day"]),
                   "cluster": int(cluster), "situation": artifacts["labels"].get(str(int(cluster)), "Unknown"),
                   "variable": variable, **dict(zip(models, values[0])),
                   "global_blend": float(weighted_blend(values, np.array(info["global_weights"]))[0]),
                   "adaptive_blend": float(weighted_blend(values, np.array(adaptive_w))[0])}
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--location", required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--lead", type=int, default=1)
    args = parser.parse_args()
    forecasts = read_processed("forecasts")
    chosen = forecasts[(forecasts["location"] == args.location) & (forecasts["date"] == pd.Timestamp(args.date))
                       & (forecasts["lead_day"] == args.lead)]
    if chosen.empty:
        raise SystemExit("No forecasts for that location/date/lead in data/processed/forecasts.csv")
    result = predict(chosen)
    print(f"\nWeather situation: cluster {result['cluster'].iat[0]} - {result['situation'].iat[0]}\n")
    result["variable"] = result["variable"].map(lambda v: f"{VARIABLE_INFO[v][0]} [{VARIABLE_INFO[v][1]}]")
    print(result.drop(columns=["location", "date", "lead_day", "cluster", "situation"]).round(2).to_string(index=False))


if __name__ == "__main__":
    from src import inference
    inference.main()
