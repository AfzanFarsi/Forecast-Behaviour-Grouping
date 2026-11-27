"""Create a clean ZIP of the project (without .venv, caches or raw downloads)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git"}


def main(target=None):
    target = Path(target or ROOT.parent / "Forecast_Behaviour_Grouping_INT396.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            relative = path.relative_to(ROOT)
            if not path.is_file() or SKIP & set(relative.parts) or path.suffix in {".pyc", ".log", ".zip", ".tmp"}:
                continue
            if relative.parts[:2] == ("data", "raw") and path.name != ".gitkeep":
                continue
            archive.write(path, Path(ROOT.name) / relative)
    print("Created", target)


if __name__ == "__main__":
    main()
