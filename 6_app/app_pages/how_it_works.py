"""How It Works: pipeline, model comparison, figures, tech stack and limitations.

Every number in the results table is read from results/improve_test_*.csv (the final, round-2 test run);
nothing is typed in by hand. The other numbers come from the project README.
"""
import pandas as pd
import streamlit as st

from shared import CAL, read_result_csv, show_figure, step_card

st.title("How It Works")
st.write("From job postings and resumes to a model that tells a match apart from a different-wording match.")

# ---------------------------------------------------------------- pipeline
st.subheader("Pipeline")
steps = [
    ("Data collection",
     "Job postings from Kalibrr and the Headcount Labs API; resumes from the Kaggle Resume Dataset."),
    ("Preprocessing",
     "Rule-based cleaning splits postings into single requirements and resumes into evidence sentences, "
     "and masks contact details."),
    ("Pairing & labeling",
     "Each requirement is paired with CV sentences that share words, share meaning, or are random. "
     "Gemini suggested a label for every pair and both team members checked them."),
    ("Modeling",
     "Two models are compared on 2,998 labeled pairs, split by CV: the 603 test pairs come from 154 CVs "
     "never seen in training."),
]
for i, (col, (title, text)) in enumerate(zip(st.columns(4), steps), start=1):
    with col:
        step_card(i, title, text)

# ---------------------------------------------------------------- models and results
st.subheader("Models")
m1, m2 = st.columns(2)
with m1.container(border=True):
    st.markdown("**Model 1: TF-IDF + Logistic Regression**")
    st.write("A word-based baseline. It sees which words the requirement and the CV sentence share, "
             "so it cannot see a skill written in other words.")
with m2.container(border=True):
    st.markdown("**Model 2: multilingual sentence embeddings + lexical features + MLP**")
    st.write("Frozen `paraphrase-multilingual-mpnet-base-v2` embeddings of both sentences, combined as "
             "[u, v, |u − v|, u · v], plus word-overlap features (TF-IDF cosine on words and character n-grams, "
             "Jaccard, shared words, lengths). A neural network with one hidden layer of 256 units classifies the pair.")
st.caption("Ablation: Model 2 with the embeddings only, without the word-overlap features.")

st.markdown("#### Results on the blind test set")
macro, per_class = read_result_csv("improve_test_macro_f1.csv"), read_result_csv("improve_test_per_class.csv")
if macro is None or per_class is None:
    st.caption("The result files in `results/` are not available in this deployment.")
else:
    names = {"M2_full_mlp": "Model 2: embeddings + lexical features + MLP",
             "M1a_tfidf_lr": "Model 1: TF-IDF + Logistic Regression",
             "M2_emb_only_mlp": "Ablation: embeddings only + MLP"}
    macro = macro.set_index("model")
    dw_f1 = per_class[per_class["class"] == "different_wording"].set_index("model")["f1"]
    table = pd.DataFrame([{
        "Model": label,
        "Macro-F1": macro.at[key, "macro_f1"],
        "95% CI": f"[{macro.at[key, 'ci_low']:.3f}, {macro.at[key, 'ci_high']:.3f}]",
        "different_wording F1": dw_f1[key],
    } for key, label in names.items()])
    st.dataframe(table, hide_index=True, column_config={
        "Model": st.column_config.TextColumn(width="large"),
        "Macro-F1": st.column_config.NumberColumn(format="%.3f"),
        "different_wording F1": st.column_config.NumberColumn(format="%.3f"),
    })
    d = macro.loc["M2_full_mlp"]
    st.markdown(f"Model 2 beats Model 1 by **{d['diff_vs_M1a_tfidf_lr']:+.3f} macro-F1** "
                f"(cluster-bootstrap 95% CI {d['diff_ci_low']:+.3f} to {d['diff_ci_high']:+.3f}). "
                "Confidence intervals resample whole CVs.")

tab1, tab2 = st.tabs(["Why word overlap is not enough", "Confusion matrices"])
with tab1:
    show_figure("eda_similarity_by_label.png")
    st.caption("Different-wording pairs are as close in meaning as matches but share few words, "
               "which TF-IDF cannot see.")
with tab2:
    show_figure("improve_confusion_matrices.png")
    st.caption("Test set (603 pairs). Rows are the true labels, columns the predicted labels. "
               "Model 2 finds 34 of the 92 different-wording pairs, Model 1 finds 27.")
with st.expander("Learning curve"):
    show_figure("learning_curve.png")
    st.caption("Cross-validated macro-F1 as the training set grows. Model 2 stays ahead at every size.")

# ---------------------------------------------------------------- calibration (numbers from model/calibration.json)
st.subheader("In the app: confidence and \"Possible evidence\"")
st.write("For each requirement the app compares it with every CV sentence and shows the sentence most likely "
         "to be evidence, together with the three closest sentences.")
if CAL:
    st.markdown(f"""**Confidence values are calibrated** with temperature scaling on cross-validation of the training
data, so they are estimates, not guarantees. When the model says "no evidence" but its closest sentence still has a
probability of being evidence of {CAL['possible_evidence_threshold']:.0%} or more, the requirement is shown as
**Possible evidence, check it**: on the training folds, about {CAL['threshold_precision']:.0%} of these really were
evidence, so a person should read the sentence.""")
    k1, k2, k3 = st.columns(3)
    k1.metric("Mean confidence", f"{CAL['mean_confidence_after']:.0%}",
              f"{CAL['mean_confidence_after'] - CAL['mean_confidence_before']:+.0%} after calibration",
              delta_color="off", border=True)
    k2.metric("Actual accuracy (out of fold)", f"{CAL['out_of_fold_accuracy']:.0%}", border=True)
    k3.metric("Calibration error (ECE)", f"{CAL['ece_after']:.3f}", f"was {CAL['ece_before']:.3f}",
              delta_color="off", border=True)
    st.caption(f"Fitted on {CAL['fitted_on']}. The model's verdicts are unchanged; only the confidence values "
               "and the extra \"possible\" state come from calibration.")

# ---------------------------------------------------------------- tech stack
st.subheader("Tech stack")
st.markdown("""
- **Data collection and cleaning:** Python, requests, BeautifulSoup, pandas
- **Labeling:** Gemini for label suggestions, checked by the team
- **Models:** scikit-learn (TF-IDF, Logistic Regression, MLP), sentence-transformers on PyTorch
- **App:** Streamlit on Streamlit Community Cloud; the MLP runs on plain NumPy weight arrays
""")

# ---------------------------------------------------------------- limitations
st.subheader("Limitations")
with st.container(border=True):
    st.markdown("""
**Labels were made with AI assistance.** Gemini labeled all pairs and both team members checked them, so the
labels still carry the judgement of an AI tool.

**The label audit changed many labels.** A blind audit with two further AI annotators (Claude and ChatGPT) confirmed
92% of the `match` and 100% of the `no_evidence` labels, but only 60% of the `different_wording` labels. All 698
`different_wording` pairs were re-checked and 304 changed. An independent 50-pair human pilot reached Cohen's kappa 0.96.

**The data are mostly English IT postings and US resumes.** The model was trained on 2,998 pairs of IT job
requirements (English and Indonesian) and LiveCareer resume sentences. Results for other fields, other languages
or other CV styles may be worse.

**It misses skills that are shown rather than named.** Different wording is the hardest class (F1 about 0.40 on
unseen CVs): the model often misses skills shown through actions instead of named, and CV sentences written in a
different style from its training resumes. Confidence values are calibrated estimates, not guarantees.

**It is a writing aid, not a hiring tool.** Use it to see which requirements your CV does not show clearly yet,
not to rank or reject candidates. Nothing you paste is stored.
""")
