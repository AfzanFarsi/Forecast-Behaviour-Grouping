import numpy as np
import pandas as pd
import pytest

from src.preprocessing import preprocess as p


def hourly(direction=0.0, rain=1.0):
    frame = pd.DataFrame({"time": pd.date_range("2025-01-01", periods=24, freq="h")})
    for name, value in [("temperature", 20.0), ("humidity", 50.0), ("rainfall", rain), ("wind_speed", 3.0),
                        ("wind_direction", direction), ("pressure", 1000.0), ("cloud_cover", 40.0)]:
        frame[name] = value
    frame["location"], frame["model"], frame["lead_day"] = "A", "M", 1
    return frame


def test_daily_values():
    day = p.to_daily(hourly(), 22).iloc[0]
    assert day["rainfall"] == pytest.approx(24)
    assert day["temperature"] == pytest.approx(20)


def test_missing_hour_voids_rain_total_but_not_mean():
    frame = hourly()
    frame.loc[0, ["rainfall", "temperature"]] = np.nan
    day = p.to_daily(frame, 22).iloc[0]
    assert np.isnan(day["rainfall"]) and day["temperature"] == pytest.approx(20)


def test_too_many_missing_hours():
    frame = hourly()
    frame.loc[:5, "temperature"] = np.nan
    assert np.isnan(p.to_daily(frame, 22).iloc[0]["temperature"])


def test_wind_direction_averages_across_north():
    frame = hourly()
    frame.loc[::2, "wind_direction"] = 350
    frame.loc[1::2, "wind_direction"] = 10
    angle = p.to_daily(frame, 22).iloc[0]["wind_direction"]
    assert abs(p.angle_difference(angle, 0)) < 0.1
    assert p.angle_difference(10, 350) == 20


def test_range_check():
    frame = hourly()
    frame.loc[0, "humidity"] = 140
    cleaned, counts = p.apply_range_checks(frame)
    assert counts["humidity"] == 1 and np.isnan(cleaned.loc[0, "humidity"])


def test_wrong_unit_is_rejected():
    record = {"model_name": "ERA5", "location": {"name": "A"},
              "response": {"hourly": {"time": ["2025-01-01T00:00"], "wind_speed_10m": [3]},
                           "hourly_units": {"wind_speed_10m": "km/h"}}}
    with pytest.raises(ValueError, match="Unexpected unit"):
        p.parse_record(record, [1])


def test_outputs(project):
    folder, cfg = project
    processed = folder / "data" / "processed"
    for name in ["forecasts", "reference_weather", "merged_weather_data", "model_skill_data", "clustering_features"]:
        assert (processed / f"{name}.csv").exists()
    merged = pd.read_csv(processed / "merged_weather_data.csv")
    assert not merged.duplicated(["location", "date", "lead_day", "model"]).any()
    assert (merged.groupby(["location", "date", "lead_day"])["model"].nunique() == len(cfg["models"])).all()
    skill = pd.read_csv(processed / "model_skill_data.csv")
    assert np.allclose(skill["error_temperature"], merged["temperature_forecast"] - merged["temperature_reference"], atol=1e-3)
