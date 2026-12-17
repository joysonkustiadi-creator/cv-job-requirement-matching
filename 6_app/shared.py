"""Code shared by every page: the cached model, file paths, class colours and page styling.

The model loader lives here (and only here) so that @st.cache_resource keeps one Matcher for the
whole app: switching pages never loads the sentence encoder again.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from matcher import MODEL_DIR, Matcher

APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR.parent / "results"          # repo-root results/, present locally and on Streamlit Cloud
CHECKER_PAGE = "app_pages/cv_checker.py"          # for st.switch_page, relative to app.py


@st.cache_resource(show_spinner="Loading the model (first run only, about a minute)...")
def load_matcher():
    m = Matcher()
    m.encode(["warm up"])                    # downloads and loads the sentence encoder once
    return m


# Confidence temperature and "possible evidence" threshold, written by calibrate_app_model.py ({} if absent).
_cal_path = MODEL_DIR / "calibration.json"
CAL = json.loads(_cal_path.read_text(encoding="utf-8")) if _cal_path.exists() else {}

# One colour per verdict. The three model classes use the colours of results/eda_similarity_by_label.png so the
# app and the figures match; "possible" is the app's extra state for a no_evidence verdict worth a second look.
CLASSES = {
    "match": {"name": "Match", "color": "#2a9d8f", "icon": "🟢",
              "blurb": "The CV shows the skill in the same words."},
    "different_wording": {"name": "Match, different wording", "color": "#e9a23b", "icon": "🟠",
                          "blurb": "The CV shows the skill, but in other words."},
    "possible": {"name": "Possible evidence, check it", "color": "#5b8def", "icon": "🔵",
                 "blurb": "The model says no evidence, but the closest sentence may still show the skill."},
    "no_evidence": {"name": "No evidence", "color": "#8d99a6", "icon": "⚪",
                    "blurb": "The CV sentence does not show the skill."},
}

# Examples from the project README.
CLASS_EXAMPLES = {
    "match": ("Proficient in SQL", "Wrote SQL queries for sales reports"),
    "different_wording": ("Business Intelligence experience", "Built Power BI dashboards for the sales team"),
    "no_evidence": ("Mastery of Tableau", "Processed data with Microsoft Excel"),
}


def result_file(name):
    """Path to a file in results/, or None when the folder is not deployed with the app."""
    path = RESULTS_DIR / name
    return path if path.exists() else None


@st.cache_data
def read_result_csv(name):
    path = result_file(name)
    return pd.read_csv(path) if path else None


def show_figure(name, caption=None):
    path = result_file(name)
    if path:
        st.image(str(path), caption=caption)    # figures are wider than the page, so they fill it
    else:
        st.caption(f"Figure `results/{name}` is not available in this deployment.")


def class_card(key, requirement=None, cv_sentence=None):
    """A card with a coloured top border for one class; optionally with an example pair."""
    c = CLASSES[key]
    example = ""
    if requirement:
        example = (f'<div class="cc-label">Requirement</div><div class="cc-text">{requirement}</div>'
                   f'<div class="cc-label">CV sentence</div><div class="cc-text">{cv_sentence}</div>')
    st.markdown(
        f'<div class="class-card" style="--c:{c["color"]}">'
        f'<div class="cc-name">{c["name"]}</div><div class="cc-key">{key}</div>'
        f'<div class="cc-blurb">{c["blurb"]}</div>{example}</div>',
        unsafe_allow_html=True)


def step_card(number, title, text):
    st.markdown(
        f'<div class="step-card"><div class="step-num">{number}</div>'
        f'<div class="step-title">{title}</div><div class="step-text">{text}</div></div>',
        unsafe_allow_html=True)


CSS = """
<style>
.block-container {max-width: 1150px; padding-top: 3.5rem;}
.hero-title {font-size: 2.6rem; font-weight: 700; line-height: 1.15; margin-bottom: .4rem;}
.hero-sub {font-size: 1.15rem; opacity: .8; max-width: 760px; margin-bottom: 1.2rem;}
.eyebrow {font-size: .8rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; opacity: .6;}

.class-card, .step-card {
  border: 1px solid rgba(128, 128, 128, .28); border-radius: .75rem;
  padding: 1rem 1.15rem; height: 100%;
}
.class-card {border-top: 5px solid var(--c);}
.cc-name {font-weight: 700; font-size: 1.1rem; color: var(--c);}
.cc-key {font-family: monospace; font-size: .8rem; opacity: .6;}
.cc-blurb {margin: .5rem 0 .2rem 0;}
.cc-label {font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
           opacity: .55; margin-top: .7rem;}
.cc-text {font-style: italic;}

.step-num {display: inline-flex; align-items: center; justify-content: center; width: 1.9rem; height: 1.9rem;
           border-radius: 50%; background: #2a9d8f; color: white; font-weight: 700; margin-bottom: .5rem;}
.step-title {font-weight: 700; margin-bottom: .3rem;}
.step-text {font-size: .92rem; opacity: .85;}

/* result metrics on the CV Checker, one colour per class */
.st-key-metric-match [data-testid="stMetric"] {border-top: 5px solid #2a9d8f;}
.st-key-metric-match [data-testid="stMetricValue"] {color: #2a9d8f;}
.st-key-metric-different_wording [data-testid="stMetric"] {border-top: 5px solid #e9a23b;}
.st-key-metric-different_wording [data-testid="stMetricValue"] {color: #e9a23b;}
.st-key-metric-possible [data-testid="stMetric"] {border-top: 5px solid #5b8def;}
.st-key-metric-possible [data-testid="stMetricValue"] {color: #5b8def;}
.st-key-metric-no_evidence [data-testid="stMetric"] {border-top: 5px solid #8d99a6;}
.st-key-metric-no_evidence [data-testid="stMetricValue"] {color: #8d99a6;}

/* the big call-to-action buttons */
.st-key-cta-top button, .st-key-cta-bottom button, .st-key-check button {
  font-size: 1.1rem; font-weight: 600; padding: .7rem 1.6rem;
}
</style>
"""
