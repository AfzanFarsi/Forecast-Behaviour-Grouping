"""Optional: save dashboard screenshots for the report and slides.

1. Start the dashboard:      streamlit run app.py
2. In a second terminal:     pip install playwright
                             python -m playwright install chromium
                             python scripts/capture_screenshots.py
3. Rebuild documents:        python -m src.reporting.report
                             python -m src.reporting.slides
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ["Overview", "Weather Situation Clusters", "Model Performance", "Clustering Evaluation",
         "Global Blending", "Adaptive Blending", "Weather Explorer"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "reports" / "screenshots"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.goto(args.url, wait_until="networkidle")
        for number, name in enumerate(PAGES, 1):
            page.get_by_test_id("stSidebar").get_by_text(name, exact=True).click()
            page.wait_for_timeout(5000)
            path = out / f"{number:02d}_{name.replace(' ', '_')}.png"
            page.screenshot(path=str(path))
            print("saved", path)
        browser.close()


if __name__ == "__main__":
    main()
