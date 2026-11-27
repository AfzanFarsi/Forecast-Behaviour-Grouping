"""Build a small synthetic project once and run the pipeline on it."""
import os

import pytest

from tests import synthetic


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo_project")
    old = {k: os.environ.get(k) for k in ("FBG_ROOT", "FBG_CONFIG")}
    os.environ["FBG_ROOT"] = str(folder)
    os.environ["FBG_CONFIG"] = str(folder / "config.yaml")
    cfg = synthetic.build_demo_project(folder)
    from src.blending import blend
    from src.clustering import train
    from src.evaluation import behaviour, summary
    from src.feature_engineering import features
    from src.preprocessing import preprocess
    from src.reporting import report, slides
    from src.visualization import figures
    for step in (preprocess, features, train, behaviour, blend, summary, figures, report, slides):
        step.run(cfg)
    yield folder, cfg
    for key, value in old.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
