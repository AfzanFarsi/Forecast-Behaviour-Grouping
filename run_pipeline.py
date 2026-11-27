"""Run the whole project in the correct order.

  python run_pipeline.py                  # download (skips existing files) and do everything
  python run_pipeline.py --skip-download  # rebuild results from files already in data/raw
  python run_pipeline.py --from clustering
"""
import argparse
import time

from src import config
from src.blending import blend
from src.clustering import train
from src.data_collection import downloader
from src.evaluation import behaviour, summary
from src.feature_engineering import features
from src.preprocessing import preprocess
from src.reporting import report, slides
from src.utils import get_logger
from src.visualization import figures

STEPS = [("download", downloader.download_all), ("preprocess", preprocess.run), ("features", features.run),
         ("clustering", train.run), ("behaviour", behaviour.run), ("blending", blend.run),
         ("summary", summary.run), ("figures", figures.run), ("report", report.run), ("slides", slides.run)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--from", dest="start", choices=[n for n, _ in STEPS], default="download")
    args = parser.parse_args()
    cfg = config.load_config()
    logger = get_logger("pipeline")
    names = [n for n, _ in STEPS]
    for name, step in STEPS[names.index(args.start):]:
        if name == "download" and args.skip_download:
            continue
        logger.info("========== STEP: %s ==========", name)
        started = time.time()
        try:
            step(cfg)
        except downloader.DailyLimitReached as error:
            raise SystemExit(f"STOPPED: {error} Run the same command again tomorrow.")
        logger.info("Step '%s' finished in %.1f s", name, time.time() - started)
    logger.info("ALL DONE. Start the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
