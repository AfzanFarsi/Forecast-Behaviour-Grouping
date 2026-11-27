"""FORECAST BEHAVIOUR ANALYTICS - Streamlit dashboard.

Start with:  streamlit run app.py
It only reads saved results; nothing is retrained when the app starts.
"""
import streamlit as st

from dashboard import navigation

st.set_page_config(page_title="Forecast Behaviour Analytics", page_icon="🌦️", layout="wide")
navigation.run()
