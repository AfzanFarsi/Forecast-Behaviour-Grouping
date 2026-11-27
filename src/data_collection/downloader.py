"""STEP 1 - Download forecasts and ERA5 reference data from Open-Meteo.

Forecasts : Previous Runs API. "temperature_2m_previous_day2" means the value the
            model predicted about 48 hours before the valid time (true lead time).
Reference : Historical Weather API with models=era5 (a reanalysis, not observations).

Raw responses are saved as compressed JSON in data/raw/. A file that already
exists is not downloaded again, so you can stop and rerun at any time.

Commands
  python -m src.data_collection.downloader --check   # quick availability test
  python -m src.data_collection.downloader           # full download
"""
import argparse
import gzip
import json
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone

import requests

from src import config
from src.utils import get_logger


class DailyLimitReached(RuntimeError):
    """The free daily quota is used up. Run the same command again tomorrow."""


def call_weight(n_variables: int, n_days: int) -> float:
    """Open-Meteo counts large requests as several calls."""
    return max(1.0, n_variables / 10) * max(1.0, n_days / 14)


class RateLimiter:
    """Sleep as needed so that we stay within the free API limits."""

    def __init__(self, per_minute, per_hour, per_day, sleep=time.sleep, clock=time.monotonic):
        self.limits = [(60, per_minute), (3600, per_hour), (86400, per_day)]
        self.history = deque()  # (time, weight)
        self.sleep = sleep
        self.clock = clock

    def wait(self, weight, logger=None):
        while True:
            now = self.clock()
            while self.history and now - self.history[0][0] >= 86400:
                self.history.popleft()
            delay = 0.0
            for window, limit in self.limits:
                recent = [(t, w) for t, w in self.history if now - t < window]
                if recent and sum(w for _, w in recent) + weight > limit:
                    if window == 86400:
                        raise DailyLimitReached("Daily request budget reached. Rerun tomorrow.")
                    delay = max(delay, window - (now - recent[0][0]) + 1)
            if delay <= 0:
                break
            if logger:
                logger.info("Rate limit: waiting %.0f seconds (normal, please keep this window open)", delay)
            self.sleep(delay)
        self.history.append((self.clock(), weight))


def date_chunks(start: str, end: str, size: int):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    while first <= last:
        stop = min(first + timedelta(days=size - 1), last)
        yield first.isoformat(), stop.isoformat()
        first = stop + timedelta(days=1)


def hourly_names(cfg, kind):
    if kind == "reference":
        return list(cfg["variables"])
    return [f"{v}_previous_day{d}" for v in cfg["variables"] for d in cfg["lead_days"]]


def build_params(cfg, location, kind, model_id, start, end):
    return {
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(hourly_names(cfg, kind)),
        "models": model_id,
        "timezone": cfg["timezone"],
        "wind_speed_unit": "ms",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
    }


def request_json(url, params, cfg, session, logger, sleep=time.sleep):
    """GET with retries. Waits longer after each failure."""
    retries = cfg["api"]["max_retries"]
    last_error = "unknown error"
    for attempt in range(1, retries + 1):
        try:
            response = session.get(url, params=params, timeout=cfg["api"]["timeout_seconds"])
            if response.status_code == 200:
                payload = response.json()
                if "hourly" not in payload:
                    raise ValueError("response has no 'hourly' block")
                return payload
            try:
                reason = response.json().get("reason", response.text[:200])
            except ValueError:
                reason = response.text[:200]
            last_error = f"HTTP {response.status_code}: {reason}"
            if response.status_code == 429:
                if "daily" in reason.lower():
                    raise DailyLimitReached(reason)
                wait = 3600 if "hourly" in reason.lower() else 65
            elif 400 <= response.status_code < 500:
                # Wrong parameter or unavailable model: retrying cannot help
                raise RuntimeError(f"Request rejected. {last_error}")
            else:
                wait = min(5 * 2 ** (attempt - 1), 120)
        except (requests.RequestException, ValueError) as error:
            last_error = str(error)
            wait = min(5 * 2 ** (attempt - 1), 120)
        if attempt < retries:
            logger.warning("Attempt %d/%d failed (%s). Retrying in %ds", attempt, retries, last_error, wait)
            sleep(wait)
    raise RuntimeError(f"Download failed after {retries} attempts: {last_error}")


def is_valid_cache(path) -> bool:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return "hourly" in json.load(handle)["response"]
    except (OSError, ValueError, KeyError, EOFError):
        return False


def planned_downloads(cfg):
    """Every file the project needs: reference + each forecast model."""
    sources = [("reference", "ERA5", cfg["reference_model"], cfg["api"]["reference_url"])]
    sources += [("forecast", name, model_id, cfg["api"]["forecast_url"])
                for name, model_id in cfg["models"].items()]
    for kind, name, model_id, url in sources:
        for location in cfg["locations"]:
            for start, end in date_chunks(cfg["period"]["start"], cfg["period"]["end"],
                                          cfg["api"]["chunk_days"]):
                slug = location["name"].replace(" ", "_")
                path = config.raw_dir() / kind / name / f"{slug}_{start}_{end}.json.gz"
                yield {"kind": kind, "model": name, "model_id": model_id, "url": url,
                       "location": location, "start": start, "end": end, "path": path}


def download_all(cfg=None, session=None):
    cfg = cfg or config.load_config()
    logger = get_logger("downloader")
    session = session or requests.Session()
    api = cfg["api"]
    limiter = RateLimiter(api["limit_per_minute"], api["limit_per_hour"], api["limit_per_day"])
    jobs = list(planned_downloads(cfg))
    todo = [job for job in jobs if not is_valid_cache(job["path"])]
    logger.info("%d files needed, %d already downloaded, %d to fetch",
                len(jobs), len(jobs) - len(todo), len(todo))
    for number, job in enumerate(todo, 1):
        params = build_params(cfg, job["location"], job["kind"], job["model_id"], job["start"], job["end"])
        days = (date.fromisoformat(job["end"]) - date.fromisoformat(job["start"])).days + 1
        limiter.wait(call_weight(len(hourly_names(cfg, job["kind"])), days), logger)
        payload = request_json(job["url"], params, cfg, session, logger)
        record = {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "url": job["url"], "params": params, "model_name": job["model"],
                  "location": job["location"], "response": payload}
        job["path"].parent.mkdir(parents=True, exist_ok=True)
        temporary = job["path"].with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(record, handle)
        temporary.replace(job["path"])  # a half-written file is never left behind
        logger.info("[%d/%d] %s | %s | %s to %s", number, len(todo), job["model"],
                    job["location"]["name"], job["start"], job["end"])
    logger.info("Download complete.")


def check_availability(cfg=None, session=None):
    """Fetch one week at the start and end of the period and report missing values."""
    cfg = cfg or config.load_config()
    logger = get_logger("downloader")
    session = session or requests.Session()
    location = cfg["locations"][0]
    start, end = date.fromisoformat(cfg["period"]["start"]), date.fromisoformat(cfg["period"]["end"])
    windows = [(start, start + timedelta(days=6)), (end - timedelta(days=6), end)]
    sources = [("reference", "ERA5", cfg["reference_model"], cfg["api"]["reference_url"])]
    sources += [("forecast", n, m, cfg["api"]["forecast_url"]) for n, m in cfg["models"].items()]
    all_ok = True
    for kind, name, model_id, url in sources:
        for first, last in windows:
            params = build_params(cfg, location, kind, model_id, first.isoformat(), last.isoformat())
            try:
                hourly = request_json(url, params, cfg, session, logger)["hourly"]
            except RuntimeError as error:
                logger.error("%s %s: %s", name, first, error)
                all_ok = False
                continue
            gaps = []
            for column in hourly_names(cfg, kind):
                values = hourly.get(column) or []
                share = sum(v is not None for v in values) / max(len(values), 1) if values else 0.0
                if share < 0.9:
                    gaps.append(f"{column} ({share:.0%})")
            if gaps:
                all_ok = False
                logger.warning("%s %s: incomplete -> %s", name, first, ", ".join(gaps))
            else:
                logger.info("%s %s: all variables available", name, first)
    logger.info("Availability check %s", "PASSED" if all_ok else "found problems (see warnings above)")
    if not all_ok:
        logger.info("If only the FIRST week is incomplete, move period.start (and the split dates) later in "
                    "config/config.yaml. If a variable is missing in both weeks, keep this log and ask for help "
                    "before downloading everything.")
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Download Open-Meteo data")
    parser.add_argument("--check", action="store_true", help="only test model/variable availability")
    args = parser.parse_args()
    try:
        if args.check:
            raise SystemExit(0 if check_availability() else 1)
        download_all()
    except DailyLimitReached as error:
        raise SystemExit(f"STOPPED: {error} Files already downloaded are kept.")


if __name__ == "__main__":
    main()
