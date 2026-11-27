"""Cached loading of saved results."""
import joblib
import pandas as pd
import streamlit as st

from src import config
from src.utils import load_json

REQUIRED = ["data/processed/data_summary.json", "data/processed/cluster_assignments.csv",
            "data/processed/clustering_features.csv", "data/processed/forecasts.csv",
            "data/processed/reference_weather.csv", "data/processed/blend_predictions_test.csv",
            "models/cluster_info.json", "models/blend_weights.json", "models/cluster_model.joblib",
            "models/feature_builder.joblib", "reports/tables/evaluation_summary.csv"]


def missing_files():
    return [name for name in REQUIRED if not (config.root() / name).exists()]


def ready():
    return not missing_files()


def _stamp(path):
    """File modification time, so the cache refreshes after the pipeline is rerun."""
    return path.stat().st_mtime


@st.cache_data
def _csv(path, stamp):
    frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def processed(name):
    path = config.processed_dir() / f"{name}.csv"
    return _csv(str(path), _stamp(path))


def table(name):
    path = config.tables_dir() / f"{name}.csv"
    return _csv(str(path), _stamp(path))


def summary():
    return load_json(config.processed_dir() / "data_summary.json")


def info():
    return load_json(config.models_dir() / "cluster_info.json")


def labels():
    return {int(k): v for k, v in load_json(config.models_dir() / "cluster_labels.json").items()}


@st.cache_resource
def _load_artifacts(stamp):
    from src.inference import load_artifacts
    return load_artifacts()


def artifacts():
    return _load_artifacts(_stamp(config.models_dir() / "blend_weights.json"))


@st.cache_data
def _cases(stamp_a, stamp_b):
    features = processed("clustering_features")
    assigned = processed("cluster_assignments")[["location", "date", "lead_day", "cluster", "pc1", "pc2"]]
    return features.merge(assigned, on=["location", "date", "lead_day"])


def cases():
    return _cases(_stamp(config.processed_dir() / "clustering_features.csv"),
                  _stamp(config.processed_dir() / "cluster_assignments.csv"))
