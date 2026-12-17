"""Same Skill, Different Words: a demo of Model 2 (Text Mining AOL, DTSC6008001).

Run locally:   streamlit run app.py        (opens http://localhost:8501)
Deploy:        Streamlit Community Cloud, main file path 6_app/app.py (or app.py if this folder is the repo)
"""
import json

import pandas as pd
import streamlit as st

from matcher import MODEL_DIR, Matcher, split_cv, split_requirements

MAX_REQ, MAX_SENT = 30, 300
_cal_path = MODEL_DIR / "calibration.json"
CAL = json.loads(_cal_path.read_text(encoding="utf-8")) if _cal_path.exists() else {}

EXAMPLE_REQ = """Experience with BI tools such as Tableau or Power BI
Proficient in SQL for data analysis
Strong communication skills with technical and non-technical stakeholders
Experience with Docker or Kubernetes
Knowledge of penetration testing"""

EXAMPLE_CV = """Built Power BI dashboards to track weekly sales for the regional team.
Wrote SQL queries to clean and join customer data from three databases.
Presented monthly results to managers and explained the numbers to non-technical staff.
Deployed web applications with Linux containers (LXC) on a private server.
Organized a university charity event with 200 participants."""

st.set_page_config(page_title="Same Skill, Different Words", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the model (first run only, about a minute)...")
def load_matcher():
    m = Matcher()
    m.encode(["warm up"])                    # downloads and loads the sentence encoder once
    return m


st.title("Same Skill, Different Words")
st.write("Check which job requirements your CV already shows, even when it uses different words.")

if "req" not in st.session_state:
    st.session_state.req, st.session_state.cv = "", ""
if st.button("Fill in an example"):
    st.session_state.req, st.session_state.cv = EXAMPLE_REQ, EXAMPLE_CV

left, right = st.columns(2)
req_text = left.text_area("Job requirements (one per line)", key="req", height=260, placeholder=EXAMPLE_REQ)
cv_text = right.text_area("CV text (paste it here)", key="cv", height=260, placeholder=EXAMPLE_CV)

if st.button("Check my CV", type="primary"):
    reqs, sents = split_requirements(req_text), split_cv(cv_text)
    if not reqs:
        st.warning("Enter at least one requirement (one per line).")
    elif not sents:
        st.warning("Paste a CV with at least one full sentence (3 words or more).")
    else:
        with st.spinner("Comparing every requirement with every CV sentence..."):
            df = load_matcher().match(reqs[:MAX_REQ], sents[:MAX_SENT])
        counts = df["_status"].value_counts()
        n = len(df)
        found = int(counts.get("match", 0) + counts.get("different_wording", 0))
        possible = int(counts.get("possible", 0))
        headline = f"{found} of {n} requirements have evidence in this CV"
        if possible:
            headline += f", {possible} more may have (check them)"
        st.subheader(headline)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Match", int(counts.get("match", 0)))
        c2.metric("Match, different wording", int(counts.get("different_wording", 0)))
        c3.metric("Possible evidence, check it", possible)
        c4.metric("No evidence", int(counts.get("no_evidence", 0)))
        if len(reqs) > MAX_REQ or len(sents) > MAX_SENT:
            st.info(f"Only the first {MAX_REQ} requirements and {MAX_SENT} CV sentences were checked.")
        st.dataframe(df[["Requirement", "Verdict", "Best CV evidence", "Confidence"]], hide_index=True, width="stretch")
        with st.expander(f"Top {len(df['_top'].iloc[0])} closest CV sentences for each requirement"):
            st.caption("Ranked by how likely each sentence is to be evidence for the requirement.")
            for r in df.to_dict("records"):
                lines = [f"{k}. {t['sentence']} ({t['p_evidence']:.0%})" for k, t in enumerate(r["_top"], start=1)]
                st.markdown(f"**{r['Requirement']}** ({r['Verdict']})  \n" + "  \n".join(lines))

st.divider()
st.markdown("""**How it works.** Each requirement is compared with every sentence of the CV by Model 2: frozen multilingual sentence
embeddings (`paraphrase-multilingual-mpnet-base-v2`) plus word-overlap features, classified by a small neural network. For each
requirement the app shows the CV sentence most likely to be evidence.""")
if CAL:
    st.markdown(f"""**Confidence and "Possible evidence".** Confidence values are calibrated with temperature scaling on
cross-validation of the training data, so they are estimates, not guarantees. When the model says "no evidence" but its closest
sentence still has a probability of being evidence of {CAL['possible_evidence_threshold']:.0%} or more, the requirement is shown as
"Possible evidence, check it": on the training folds, about {CAL['threshold_precision']:.0%} of these really were evidence, so a
person should read the sentence.""")
st.markdown("""**Limits.** Trained on 2,998 pairs of IT job requirements (English and Indonesian) and LiveCareer resume sentences, labeled with AI assistance;
macro-F1 0.664 on unseen CVs (different-wording F1 0.40). It often misses skills shown through actions instead of named, and CV
sentences written in a different style from its training resumes. It is a writing aid for applicants, not a hiring decision.
Nothing you paste is stored.""")
