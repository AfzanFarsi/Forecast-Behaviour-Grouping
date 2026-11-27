"""Load settings and build project paths.

All paths are relative to the project folder, so the project works wherever you
extract it. Tests can point the project somewhere else with FBG_ROOT/FBG_CONFIG.
"""
import os
from pathlib import Path

import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]


def root() -> Path:
    """Folder that holds data/, models/, reports/ and logs/."""
    return Path(os.environ.get("FBG_ROOT", CODE_ROOT)).resolve()


def load_config(path=None) -> dict:
    path = Path(path or os.environ.get("FBG_CONFIG", CODE_ROOT / "config" / "config.yaml"))
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def folder(*parts) -> Path:
    """Return (and create) a sub-folder of the project root."""
    path = root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_dir() -> Path:
    return folder("data", "raw")


def processed_dir() -> Path:
    return folder("data", "processed")


def models_dir() -> Path:
    return folder("models")


def tables_dir() -> Path:
    return folder("reports", "tables")


def figures_dir() -> Path:
    return folder("reports", "figures")
