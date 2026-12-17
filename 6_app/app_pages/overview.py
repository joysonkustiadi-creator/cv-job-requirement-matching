"""Overview: the problem, the three classes with examples, and a way into the CV Checker."""
import streamlit as st

from shared import CHECKER_PAGE, CLASS_EXAMPLES, class_card

st.markdown('<div class="eyebrow">Text Mining project · BINUS University</div>'
            '<div class="hero-title">Same Skill, Different Words</div>'
            '<div class="hero-sub">Keyword filters miss skills that a CV describes in other words. '
            'A requirement asks for <i>Business Intelligence experience</i>, the CV says '
            '<i>Built Power BI dashboards</i>, and a keyword search sees no match. '
            'This model compares meaning, not only shared words.</div>',
            unsafe_allow_html=True)

if st.button("Try it now →", type="primary", key="cta-top"):
    st.switch_page(CHECKER_PAGE)

st.write("")
# Figures from the project README.
c1, c2, c3 = st.columns(3)
c1.metric("Labeled pairs", "2,998", border=True)
c2.metric("Test pairs from unseen CVs", "603", help="From 154 CVs that were never seen in training.", border=True)
c3.metric("Macro-F1 on the test set", "0.664", help="Model 2. See How It Works for the comparison.", border=True)

st.subheader("What the model does")
st.write("It reads one job requirement and one CV sentence, and puts the pair in one of three classes. "
         "The CV Checker does this for every requirement against every sentence of your CV, "
         "and keeps the best evidence for each requirement.")

cols = st.columns(3)
for col, (key, (req, cv)) in zip(cols, CLASS_EXAMPLES.items()):
    with col:
        class_card(key, req, cv)
st.caption("In the CV Checker, a requirement can also be marked **Possible evidence, check it**: the model "
           "says no evidence, but the closest CV sentence may still show the skill, so read it yourself.")

st.write("")
with st.container(border=True):
    left, right = st.columns([3, 1], vertical_alignment="center")
    left.markdown("**Ready to check your own CV?** Paste the job requirements and your CV, "
                  "and see which requirements your CV already shows.")
    if right.button("Try it now →", type="primary", key="cta-bottom"):
        st.switch_page(CHECKER_PAGE)
