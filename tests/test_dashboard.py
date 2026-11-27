"""Open every dashboard page without a browser and check that nothing crashes."""
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.navigation import MENU
from src import config

PAGES = [view for items in MENU.values() for _, view, _, _ in items]
APP = str(config.CODE_ROOT / "app.py")


def script(view_name):
    from dashboard import navigation
    navigation.render(view_name)


def open_page(view_name):
    return AppTest.from_function(script, args=(view_name,), default_timeout=90).run()


@pytest.mark.parametrize("view_name", PAGES)
def test_page_renders(project, view_name):
    app = open_page(view_name)
    assert not app.exception, [e.value for e in app.exception]
    assert len(app.subheader) >= 1


def test_app_starts_with_menu(project):
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    assert app.subheader[0].value == "Overview"
    assert len(app.sidebar.radio) == 0  # navigation is a menu, not radio buttons


def test_every_variable_and_period(project):
    app = open_page("performance")
    for period in ["validation", "train", "test"]:
        app.selectbox[0].set_value(period).run()
        assert not app.exception
    for variable in ["rainfall", "wind_direction"]:
        app.selectbox[1].set_value(variable).run()
        app.radio[0].set_value("correlation").run()
        assert not app.exception


def test_empty_project_shows_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("FBG_ROOT", str(tmp_path))
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    assert "not been generated" in app.warning[0].value
