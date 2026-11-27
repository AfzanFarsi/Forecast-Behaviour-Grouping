"""Sidebar menu: grouped pages with icons, and the shared frame around each page."""
from pathlib import Path

import streamlit as st

from dashboard import data, views

ASSETS = Path(__file__).parent / "assets"

# section heading -> list of (menu label, view function name, Material icon, web address)
# An empty heading puts the item at the top without a group title.
MENU = {
    "": [("Overview", "overview", "home", "overview")],
    "Analyse": [("Weather Situation Clusters", "clusters", "bubble_chart", "situations"),
                ("Model Performance", "performance", "speed", "performance"),
                ("Clustering Evaluation", "evaluation", "analytics", "evaluation")],
    "Blending": [("Global Blending", "global_blending", "balance", "global-blend"),
                 ("Adaptive Blending", "adaptive_blending", "tune", "adaptive-blend")],
    "Explore": [("Weather Explorer", "explorer", "travel_explore", "explorer")],
    "Project": [("About Project", "about", "info", "about")],
}


def render(view_name: str) -> None:
    """Draw the header, check that results exist, then draw the chosen page."""
    views.style()
    views.header()
    view = getattr(views, view_name)
    if view_name == "about":
        view()
    elif not data.ready():
        views.setup_help()
    else:
        if data.summary()["data_source"] != "open-meteo":
            st.error("SYNTHETIC TEST DATA: these numbers are artificial and do not describe real weather or models.")
        view()


def _page(label, view_name, icon, address):
    def show():
        render(view_name)
    return st.Page(show, title=label, icon=f":material/{icon}:", url_path=address,
                   default=view_name == "overview")


def run() -> None:
    # st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))
    # Logo disabled temporarily to avoid image loading error
    pages = {section: [_page(*item) for item in items] for section, items in MENU.items()}
    chosen = st.navigation(pages, position="sidebar", expanded=True)
    st.sidebar.caption("Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). "
                       "Reference: ERA5 reanalysis. Historical study, not a live forecast.")
    chosen.run()
