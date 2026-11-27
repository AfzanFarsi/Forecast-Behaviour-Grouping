"""Small helpers shared by all modules."""
import json
import logging
import sys

import numpy as np
import pandas as pd

from src import config

# variable -> (short name, display name, unit)
VARIABLE_INFO = {
    "temperature": ("Temperature (daily mean)", "°C"),
    "humidity": ("Relative humidity (daily mean)", "%"),
    "rainfall": ("Rainfall (daily total)", "mm"),
    "wind_speed": ("Wind speed (daily mean)", "m/s"),
    "pressure": ("Surface pressure (daily mean)", "hPa"),
    "cloud_cover": ("Cloud cover (daily mean)", "%"),
}
SCALAR_VARIABLES = list(VARIABLE_INFO)
KEYS = ["location", "date", "lead_day"]


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        for handler in (logging.StreamHandler(sys.stdout),
                        logging.FileHandler(config.folder("logs") / "pipeline.log", encoding="utf-8")):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def split_of(dates: pd.Series, cfg: dict) -> pd.Series:
    """Label each date as train / validation / test using the config boundaries."""
    dates = pd.to_datetime(dates)
    train_end = pd.Timestamp(cfg["splits"]["train_end"])
    val_end = pd.Timestamp(cfg["splits"]["validation_end"])
    labels = np.where(dates <= train_end, "train", np.where(dates <= val_end, "validation", "test"))
    return pd.Series(labels, index=dates.index)


def season_of(dates: pd.Series) -> pd.Series:
    """India Meteorological Department seasons."""
    names = {1: "Winter", 2: "Winter", 3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
             6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
             10: "Post-monsoon", 11: "Post-monsoon", 12: "Post-monsoon"}
    return pd.to_datetime(dates).dt.month.map(names)


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(config.tables_dir() / f"{name}.csv")


def save_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(config.tables_dir() / f"{name}.csv", index=False)


def read_processed(name: str) -> pd.DataFrame:
    path = config.processed_dir() / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline steps first "
                                "(python run_pipeline.py).")
    frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    return frame


def save_json(obj, path) -> None:
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        return str(value)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, default=convert)


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
