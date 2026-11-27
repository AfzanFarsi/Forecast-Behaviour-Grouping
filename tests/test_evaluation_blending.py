import numpy as np
import pandas as pd
import pytest

from src.blending.blend import inverse_error_weights, weighted_blend
from src.evaluation.behaviour import permutation_test, skill_separation
from src.evaluation.metrics import basic_metrics, block_bootstrap_mean, holm_adjust, rain_scores


def test_basic_metrics():
    m = basic_metrics([2, 4, 6, np.nan], [1, 4, 8, 3])
    assert m["n"] == 3
    assert m["mae"] == pytest.approx(1)
    assert m["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert m["bias"] == pytest.approx(-1 / 3)


def test_rain_scores():
    s = rain_scores([5, 5, 0, 0], [5, 0, 5, 0], 2.5)
    assert (s["pod"], s["far"], s["csi"]) == pytest.approx((0.5, 0.5, 1 / 3))


def test_separation_zero_when_relative_skill_is_equal():
    errors = np.vstack([np.tile([1.0, 2.0], (50, 1)), np.tile([3.0, 6.0], (50, 1))])
    labels = np.repeat([0, 1], 50)
    bss, eta = skill_separation(errors, labels)
    assert bss == pytest.approx(0, abs=1e-12) and eta == pytest.approx(1)


def test_separation_detects_swapped_skill():
    errors = np.vstack([np.tile([1.0, 3.0], (70, 1)), np.tile([3.0, 1.0], (70, 1))])
    labels = np.repeat([0, 1], 70)
    cases = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=140), "location": "A", "lead_day": 1})
    observed, p_value, null_mean = permutation_test(cases, errors, labels, 7, 200, 0)
    assert observed == pytest.approx(0.5)
    assert p_value < 0.05 and null_mean < observed


def test_bootstrap_and_holm():
    mean, low, high = block_bootstrap_mean(np.ones(70), np.arange(70) // 7, 100, 0)
    assert (mean, low, high) == (1, 1, 1)
    assert np.allclose(holm_adjust([0.01, 0.04, 0.5]), [0.03, 0.08, 0.5])


def test_weights():
    w = inverse_error_weights([1, 2, 4])
    assert w.sum() == pytest.approx(1)
    assert np.allclose(w, [4 / 7, 2 / 7, 1 / 7])
    assert np.allclose(inverse_error_weights([0, 2, 3]), [1, 0, 0])
    assert np.allclose(inverse_error_weights([1, np.nan, 1]), [0.5, 0, 0.5])
    assert np.allclose(inverse_error_weights([np.nan, np.nan]), [0.5, 0.5])
    assert np.isfinite(inverse_error_weights([1e-5, 100], power=4)).all()


def test_blend_handles_missing_forecasts():
    F = np.array([[10, 20], [np.nan, 20], [np.nan, np.nan]])
    out = weighted_blend(F, [0.75, 0.25])
    assert out[0] == 12.5 and out[1] == 20 and np.isnan(out[2])
    assert weighted_blend([[np.nan, 7]], [1, 0])[0] == 7


def test_weights_do_not_use_test_data(project):
    """Changing every test-period reference value must not change any weight."""
    folder, cfg = project
    from src.blending import blend
    from src.utils import load_json
    path = folder / "data" / "processed" / "merged_weather_data.csv"
    weights_path = folder / "models" / "blend_weights.json"
    before = load_json(weights_path)
    original = path.read_bytes()
    try:
        merged = pd.read_csv(path)
        test = merged["date"] > cfg["splits"]["validation_end"]
        for column in [c for c in merged.columns if c.endswith("_reference")]:
            merged.loc[test, column] = merged.loc[test, column] * 3 + 11
        merged.to_csv(path, index=False)
        blend.run(cfg)
        assert load_json(weights_path) == before
    finally:
        path.write_bytes(original)
        blend.run(cfg)


def test_prediction_pipeline_matches_saved_test_predictions(project):
    folder, cfg = project
    from src.inference import predict
    forecasts = pd.read_csv(folder / "data" / "processed" / "forecasts.csv", parse_dates=["date"])
    saved = pd.read_csv(folder / "data" / "processed" / "blend_predictions_test.csv", parse_dates=["date"])
    row = saved.iloc[5]
    case = forecasts[(forecasts["location"] == row["location"]) & (forecasts["date"] == row["date"])
                     & (forecasts["lead_day"] == row["lead_day"])]
    out = predict(case).set_index("variable").loc[row["variable"]]
    assert out["global_blend"] == pytest.approx(row["Global blend"], abs=1e-2)
    assert out["adaptive_blend"] == pytest.approx(row["Adaptive blend"], abs=1e-2)
    assert out["cluster"] == row["cluster"]


def test_deliverables(project):
    folder, _ = project
    from pptx import Presentation
    assert (folder / "reports" / "INT396_Project_Report.docx").stat().st_size > 100_000
    assert 10 <= len(Presentation(folder / "reports" / "INT396_Presentation.pptx").slides) <= 12
    summary = pd.read_csv(folder / "reports" / "tables" / "evaluation_summary.csv")
    assert list(summary.columns) == ["Metric", "Result", "Interpretation"]
