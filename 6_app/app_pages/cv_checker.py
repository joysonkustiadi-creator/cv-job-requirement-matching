"""CV Checker: paste requirements and a CV, and see which requirements the CV shows."""
import streamlit as st

from matcher import split_cv, split_requirements
from shared import CLASSES, load_matcher

MAX_REQ, MAX_SENT = 30, 300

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

st.title("CV Checker")

if "req" not in st.session_state:
    st.session_state.req, st.session_state.cv = "", ""

intro, fill = st.columns([4, 1], vertical_alignment="bottom")
intro.write("Paste the job requirements and your CV. For each requirement you get the CV sentence that "
            "shows it best, even when it uses different words.")
if fill.button("Fill in an example", icon=":material/edit_note:"):
    st.session_state.req, st.session_state.cv = EXAMPLE_REQ, EXAMPLE_CV

left, right = st.columns(2)
with left.container(border=True):
    req_text = st.text_area("Job requirements (one per line)", key="req", height=260, placeholder=EXAMPLE_REQ)
    st.caption(f"One requirement per line. The first {MAX_REQ} are checked.")
with right.container(border=True):
    cv_text = st.text_area("CV text (paste it here)", key="cv", height=260, placeholder=EXAMPLE_CV)
    st.caption(f"Any layout works; it is split into sentences. The first {MAX_SENT} are checked.")

check = st.button("Check my CV", type="primary", key="check", icon=":material/search:")
st.caption("Nothing you paste is stored.")

if check:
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
        st.divider()
        st.subheader(headline)
        for col, key in zip(st.columns(4), CLASSES):
            with col.container(key=f"metric-{key}"):
                st.metric(CLASSES[key]["name"], int(counts.get(key, 0)), border=True)
        if len(reqs) > MAX_REQ or len(sents) > MAX_SENT:
            st.info(f"Only the first {MAX_REQ} requirements and {MAX_SENT} CV sentences were checked.")

        # Display copy only: a coloured marker on the verdict and confidence as a number for the bar.
        view = df[["Requirement", "Verdict", "Best CV evidence", "Confidence"]].copy()
        view["Verdict"] = [f"{CLASSES[s]['icon']} {verdict}" for s, verdict in zip(df["_status"], df["Verdict"])]
        view["Confidence"] = df["Confidence"].str.rstrip("%").astype(int)
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "Requirement": st.column_config.TextColumn(width="medium"),
            "Verdict": st.column_config.TextColumn(width="medium"),
            "Best CV evidence": st.column_config.TextColumn(width="large"),
            "Confidence": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%d%%",
                help="Calibrated probability of the verdict; for \"Possible evidence\", the probability that "
                     "the closest sentence is evidence. An estimate, not a guarantee."),
        })

        with st.expander(f"Top {len(df['_top'].iloc[0])} closest CV sentences for each requirement"):
            st.caption("Ranked by how likely each sentence is to be evidence for the requirement.")
            for r in df.to_dict("records"):
                lines = [f"{k}. {t['sentence']} ({t['p_evidence']:.0%})" for k, t in enumerate(r["_top"], start=1)]
                st.markdown(f"{CLASSES[r['_status']]['icon']} **{r['Requirement']}** ({r['Verdict']})  \n"
                            + "  \n".join(lines))
else:
    st.info("Results appear here after you click **Check my CV**. "
            "The first check after the app wakes up takes about a minute while the model loads.",
            icon=":material/info:")
