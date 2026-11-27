"""STEP 3 - Describe each weather situation using FORECAST information only.

One row = one (location, date, lead day). Inputs come from the three forecasts
(their average and their disagreement). ERA5 values and forecast errors are never
used here, so there is no target leakage, and the same features can be built for
a brand-new forecast.

Command: python -m src.feature_engineering.features
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.utils import KEYS, get_logger, read_processed, save_table, season_of, split_of

CANDIDATES = {
    "temperature": "Heat level (multi-model mean, °C)",
    "temperature_anomaly": "Warmer/colder than usual for that place and month",
    "temperature_range": "Daily max minus min (sky and dryness signal)",
    "humidity": "Moisture in the air (%)",
    "rain_log": "log(1 + rain mm); the log reduces the effect of extreme totals",
    "wind_speed": "Mean wind (m/s)",
    "wind_speed_max": "Strongest wind of the day (m/s)",
    "wind_u": "West-to-east wind component",
    "wind_v": "South-to-north wind component",
    "pressure_anomaly": "Pressure relative to normal for that place and month (removes altitude)",
    "cloud_cover": "Cloudiness (%)",
    "temperature_spread": "Model disagreement on temperature",
    "rain_spread_log": "log(1 + model disagreement on rain)",
    "wind_spread": "Model disagreement on wind speed",
    "season_sin": "Time of year (cyclic, part 1)",
    "season_cos": "Time of year (cyclic, part 2)",
}
NOT_CLUSTERED = {
    "lead_day": "Reported per cluster; excluded so that clusters describe weather, not forecast age",
    "location / region": "Reported per cluster; excluded so that clusters are not just a map",
    "rain_category, humid_flag, windy_flag": "Readable indicators; they repeat continuous features",
}


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Limit extreme values to the 0.5th-99.5th percentile learnt from training data."""

    def __init__(self, low=0.005, high=0.995):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.quantile(X, self.low, axis=0)
        self.upper_ = np.quantile(X, self.high, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


class SituationFeatureBuilder:
    """Learns climatology, feature selection and scaling from the training period."""

    def __init__(self, correlation_drop=0.95):
        self.correlation_drop = correlation_drop

    @staticmethod
    def aggregate(forecasts: pd.DataFrame) -> pd.DataFrame:
        """Combine the models into one description per case."""
        grouped = forecasts.groupby(KEYS, sort=True)
        mean_columns = ["temperature", "temperature_min", "temperature_max", "humidity", "rainfall",
                        "wind_speed", "wind_speed_max", "wind_u", "wind_v", "pressure", "cloud_cover"]
        table = grouped[mean_columns].mean()
        spread = grouped[["temperature", "rainfall", "wind_speed"]].std(ddof=0)
        table["temperature_range"] = table["temperature_max"] - table["temperature_min"]
        table["rain_log"] = np.log1p(table["rainfall"].clip(lower=0))
        table["temperature_spread"] = spread["temperature"]
        table["rain_spread_log"] = np.log1p(spread["rainfall"])
        table["wind_spread"] = spread["wind_speed"]
        table = table.reset_index()
        angle = 2 * np.pi * (table["date"].dt.dayofyear - 1) / 365.25
        table["season_sin"] = np.sin(angle)
        table["season_cos"] = np.cos(angle)
        table["month"] = table["date"].dt.month
        return table

    def _add_anomalies(self, table):
        table = table.merge(self.climatology_, on=["location", "month"], how="left")
        for name in ("temperature", "pressure"):
            fallback = table["location"].map(self.location_mean_[name])
            table[f"{name}_anomaly"] = table[name] - table[f"{name}_normal"].fillna(fallback)
        return table

    def fit(self, train_forecasts: pd.DataFrame):
        table = self.aggregate(train_forecasts)
        self.climatology_ = (table.groupby(["location", "month"])[["temperature", "pressure"]].mean()
                             .rename(columns=lambda c: f"{c}_normal").reset_index())
        self.location_mean_ = table.groupby("location")[["temperature", "pressure"]].mean().to_dict()
        table = self._add_anomalies(table)
        correlation = table[list(CANDIDATES)].corr().abs()
        selected, self.dropped_ = [], {}
        for name in CANDIDATES:
            twin = next((s for s in selected if correlation.loc[name, s] > self.correlation_drop), None)
            if table[name].std() < 1e-9:
                self.dropped_[name] = "constant in training data"
            elif twin:
                self.dropped_[name] = f"correlation above {self.correlation_drop} with {twin}"
            else:
                selected.append(name)
        self.features_ = selected
        self.pipeline_ = Pipeline([("impute", SimpleImputer(strategy="median")),
                                   ("clip", QuantileClipper()),
                                   ("scale", StandardScaler())])
        self.pipeline_.fit(table[selected].to_numpy())
        return self

    def table(self, forecasts: pd.DataFrame) -> pd.DataFrame:
        """Readable (unscaled) feature table."""
        table = self._add_anomalies(self.aggregate(forecasts))
        table["rain_category"] = pd.cut(table["rainfall"], [-np.inf, 0.1, 2.5, 15.6, 64.5, np.inf],
                                        labels=["Dry", "Very light", "Light", "Moderate", "Heavy"],
                                        right=False).astype(str)
        table["humid_flag"] = (table["humidity"] >= 70).astype(int)
        table["windy_flag"] = (table["wind_speed"] >= 5).astype(int)
        return table

    def scale(self, table: pd.DataFrame) -> np.ndarray:
        return self.pipeline_.transform(table[self.features_].to_numpy())


def run(cfg=None):
    cfg = cfg or config.load_config()
    logger = get_logger("features")
    forecasts = read_processed("forecasts")
    split = split_of(forecasts["date"], cfg)
    for name in ("train", "validation", "test"):
        if not (split == name).any():
            raise ValueError(f"The '{name}' period has no data. Check the dates in config.yaml.")
    builder = SituationFeatureBuilder(cfg["clustering"]["correlation_drop"]).fit(forecasts[split == "train"])
    table = builder.table(forecasts)
    table["split"] = split_of(table["date"], cfg)
    table["season"] = season_of(table["date"])
    regions = {loc["name"]: loc["region"] for loc in cfg["locations"]}
    table["region"] = table["location"].map(regions)
    table.to_csv(config.processed_dir() / "clustering_features.csv", index=False, float_format="%.5f")
    joblib.dump(builder, config.models_dir() / "feature_builder.joblib")

    rows = [{"feature": n, "used_for_clustering": "yes" if n in builder.features_ else "no",
             "reason": CANDIDATES[n] if n in builder.features_ else builder.dropped_.get(n, "")}
            for n in CANDIDATES]
    rows += [{"feature": n, "used_for_clustering": "no", "reason": r} for n, r in NOT_CLUSTERED.items()]
    save_table(pd.DataFrame(rows), "feature_selection")
    logger.info("Features used (%d): %s", len(builder.features_), ", ".join(builder.features_))
    return builder


if __name__ == "__main__":
    # import through the package so the saved object can be loaded from other scripts
    from src.feature_engineering import features
    features.run()
