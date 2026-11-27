import joblib
import numpy as np
import pandas as pd
import pytest

from src.clustering.models import SituationClusterer
from src.clustering.stability import stability_scores
from src.utils import load_json


@pytest.fixture
def blobs():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [8, 8], [0, 9]])
    truth = np.repeat([0, 1, 2], [150, 100, 50])
    return centres[truth] + rng.normal(0, 0.5, (300, 2)), truth


@pytest.mark.parametrize("algorithm,params", [("KMeans", {"k": 3}), ("Agglomerative", {"k": 3}),
                                              ("GaussianMixture", {"k": 3}), ("DBSCAN", {"eps": 1.0, "min_samples": 5})])
def test_algorithms_recover_obvious_groups(blobs, algorithm, params):
    X, truth = blobs
    model = SituationClusterer(algorithm, params).fit(X)
    assert model.n_clusters_ == 3
    assert np.mean(model.predict(X) == truth) > 0.97  # numbered from largest to smallest
    scores = stability_scores(model, X, np.arange(300) // 5, 5, 0.8, 1)
    assert scores["mean_ari"] > 0.95


def test_dbscan_marks_far_point_as_noise(blobs):
    model = SituationClusterer("DBSCAN", {"eps": 1.0, "min_samples": 5}).fit(blobs[0])
    assert model.predict([[100, 100]])[0] == -1


def test_features_have_no_leakage(project):
    folder, cfg = project
    builder = joblib.load(folder / "models" / "feature_builder.joblib")
    assert not [f for f in builder.features_ if "error" in f or "reference" in f]
    forecasts = pd.read_csv(folder / "data" / "processed" / "forecasts.csv", parse_dates=["date"])
    train = forecasts[forecasts["date"] <= cfg["splits"]["train_end"]]
    # the saved scaler must equal one fitted on training forecasts only
    from src.feature_engineering.features import SituationFeatureBuilder
    again = SituationFeatureBuilder(cfg["clustering"]["correlation_drop"]).fit(train)
    assert np.allclose(builder.pipeline_["scale"].mean_, again.pipeline_["scale"].mean_)
    table = builder.table(forecasts)
    assert np.isfinite(builder.scale(table)).all()
    assert "lead_day" not in builder.features_


def test_missing_forecast_value_is_imputed(project):
    folder, _ = project
    builder = joblib.load(folder / "models" / "feature_builder.joblib")
    forecasts = pd.read_csv(folder / "data" / "processed" / "forecasts.csv", parse_dates=["date"]).head(30).copy()
    forecasts["cloud_cover"] = np.nan
    assert np.isfinite(builder.scale(builder.table(forecasts))).all()


def test_clustering_outputs(project):
    folder, _ = project
    info = load_json(folder / "models" / "cluster_info.json")
    assert info["n_clusters"] >= 2
    assert -1 <= info["silhouette"] <= 1
    assert info["stability_ari"] <= 1
    table = pd.read_csv(folder / "reports" / "tables" / "clustering_all_candidates.csv")
    assert set(table["algorithm"]) == {"KMeans", "Agglomerative", "DBSCAN", "GaussianMixture"}
    assert table["selected"].sum() == 1


def test_noise_is_filled_only_for_scoring(blobs):
    from src.clustering.train import fill_noise
    X, truth = blobs
    labels = truth.copy()
    labels[:5] = -1
    filled = fill_noise(X, labels)
    assert (filled == truth).all() and (labels[:5] == -1).all()
