"""Same Skill, Different Words: a demo of Model 2 (Text Mining AOL, DTSC6008001).

Run locally:   streamlit run app.py        (opens http://localhost:8501)
Deploy:        Streamlit Community Cloud, main file path 6_app/app.py (or app.py if this folder is the repo)

This file is only the entry point: page config, shared styling and navigation.
The pages are in app_pages/; the cached model and shared helpers are in shared.py.
"""
import streamlit as st

from shared import CSS

st.set_page_config(page_title="Same Skill, Different Words", page_icon="📄", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

# Keep the CV Checker's text areas filled when the user visits another page and comes back
# (Streamlit otherwise drops the state of widgets that are not on the current page).
for key in ("req", "cv"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

pages = [
    st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True),
    st.Page("app_pages/how_it_works.py", title="How It Works", icon=":material/insights:"),
    st.Page("app_pages/cv_checker.py", title="CV Checker", icon=":material/fact_check:"),
]
st.navigation(pages, position="top").run()
