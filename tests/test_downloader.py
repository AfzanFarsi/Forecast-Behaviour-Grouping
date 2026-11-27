"""Downloader tests. A fake session is used, so no internet is needed."""
import pytest
import requests

from src.data_collection import downloader as d
from src.utils import get_logger
from tests.synthetic import fake_response, small_config


class Response:
    def __init__(self, status, payload):
        self.status_code, self.payload, self.text = status, payload, str(payload)

    def json(self):
        return self.payload


class Session:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def get(self, *args, **kwargs):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def request(session):
    return d.request_json("u", {}, small_config(), session, get_logger("test"), sleep=lambda s: None)


def test_retries_then_succeeds():
    session = Session([requests.ConnectionError("down"), Response(500, {}), Response(200, {"hourly": {}})])
    assert request(session) == {"hourly": {}}
    assert session.calls == 3


def test_bad_request_is_not_retried():
    session = Session([Response(400, {"reason": "invalid model"})])
    with pytest.raises(RuntimeError, match="invalid model"):
        request(session)
    assert session.calls == 1


def test_daily_limit_stops():
    with pytest.raises(d.DailyLimitReached):
        request(Session([Response(429, {"reason": "Daily API request limit exceeded."})]))


def test_chunks_cover_period_without_overlap():
    chunks = list(d.date_chunks("2024-01-01", "2024-12-31", 91))
    assert chunks[0][0] == "2024-01-01" and chunks[-1][1] == "2024-12-31"
    import pandas as pd
    days = sum(len(pd.date_range(a, b)) for a, b in chunks)
    assert days == 366


def test_request_parameters_ask_for_lead_times():
    cfg = small_config()
    params = d.build_params(cfg, cfg["locations"][0], "forecast", "gfs_seamless", "2024-04-01", "2024-04-02")
    assert "temperature_2m_previous_day2" in params["hourly"]
    assert params["wind_speed_unit"] == "ms"


def test_call_weight():
    assert d.call_weight(7, 7) == 1
    assert d.call_weight(15, 14) == pytest.approx(1.5)
    assert d.call_weight(10, 28) == pytest.approx(2.0)


def test_rate_limiter_waits():
    now = [0.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    limiter = d.RateLimiter(10, 1000, 10000, sleep=sleep, clock=lambda: now[0])
    limiter.wait(8)
    limiter.wait(8)
    assert slept and now[0] >= 60


def test_cached_files_are_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setenv("FBG_ROOT", str(tmp_path))
    cfg = small_config()
    cfg["locations"] = cfg["locations"][:1]
    cfg["period"] = {"start": "2024-04-01", "end": "2024-04-10"}
    jobs = list(d.planned_downloads(cfg))
    session = Session([Response(200, fake_response(cfg, j)) for j in jobs])
    d.download_all(cfg, session)
    assert session.calls == len(jobs)
    d.download_all(cfg, session)
    assert session.calls == len(jobs)
    jobs[0]["path"].write_bytes(b"broken")
    assert not d.is_valid_cache(jobs[0]["path"])
