# Same Skill, Different Words: Semantic Matching of CV Evidence to Job Requirements

[![Open the app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cv-job-requirement-matching.streamlit.app)

**Try it live:** [cv-job-requirement-matching.streamlit.app](https://cv-job-requirement-matching.streamlit.app). Paste job requirements and a CV, and see which requirements the CV already shows, even in other words.

Keyword filters miss skills that a CV describes in other words. This project classifies a pair of
sentences, one job requirement and one CV sentence, into three classes:

| Class | Example requirement | Example CV sentence |
| --- | --- | --- |
| match | Proficient in SQL | Wrote SQL queries for sales reports |
| different_wording | Business Intelligence experience | Built Power BI dashboards for the sales team |
| no_evidence | Mastery of Tableau | Processed data with Microsoft Excel |

Two models are compared on 2,998 labeled pairs, split by CV so the 603 test pairs come from 154 CVs never seen in training.

## Results (blind test set)

| Model | Macro-F1 [95% CI] | different_wording F1 |
| --- | --- | --- |
| **Model 2: frozen multilingual sentence embeddings + lexical features + MLP** | **0.664** [0.624, 0.698] | **0.402** |
| Model 1: TF-IDF + Logistic Regression | 0.595 [0.554, 0.638] | 0.316 |
| Ablation: embeddings only + MLP | 0.584 [0.538, 0.630] | 0.368 |

Model 2 beats Model 1 by +0.069 macro-F1 (cluster-bootstrap 95% CI +0.026 to +0.110). Confidence intervals resample whole CVs.

![Similarity by label](results/eda_similarity_by_label.png)

Different-wording pairs are as close in meaning as matches but share few words, which TF-IDF cannot see.

## Repository structure

```
src/                     shared modules: cleaning, field rules, pairing, features and evaluation
1_data_collection/       Kalibrr scraper, Headcount Labs API client
2_preprocessing/         02 requirements, 03 CV sentences
3_pairs_and_labeling/    04 candidate pairs, AI-assisted labeling (Gemini), 05 final labels, label audit
4_eda/                   05b exploratory data analysis
5_modeling/              06 models (round 1), 07 tuning, learning curve, leave-one-field-out (round 2)
6_app/                   Streamlit demo app with the final model weights
results/                 metrics (CSV) and figures (PNG)
data/                    not published: see data/README.md
labeling/                not published (labeling sheets)
docs/                    detailed project notes (pipeline, labeling workflow, label audit)
```

Every notebook starts by switching to the repository root and adding `src/` to the import path, so it can be run from its own folder.

## Reproduce

1. `pip install -r requirements.txt`
2. Get the data (it is not redistributed here, see `data/README.md`):
   - Resumes: download the Kaggle [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) and put `Resume.csv` in `data/raw/resumes/`.
   - Job postings: create a free Headcount Labs API key, set it as the environment variable `HEADCOUNTLABS_API_KEY`, then run `python 1_data_collection/fetch_headcount.py`. The Kalibrr scraper (`scrape_kalibrr.py`) follows robots.txt and waits between requests; check the site's terms before you use it.
3. Run the notebooks in folder order: `python run_pipeline.py` runs 02, 03 and 04. Label the pairs (`3_pairs_and_labeling/ai_label.py` with `GEMINI_API_KEY`, then human checking), run 05, 05b, 06 and 07.

Results will differ somewhat from the table above, because postings change over time and the labels depend on the annotators.

## Demo app

Live at **https://cv-job-requirement-matching.streamlit.app**, deployed on Streamlit Community Cloud from `6_app/app.py`
in this repository (every push to `main` updates it). It runs the final Model 2, refit on all 2,998 labeled pairs.
The first check after the app wakes up takes about a minute while the sentence encoder loads.

Run it locally:

```
cd 6_app
pip install -r requirements.txt
streamlit run app.py
```

## Labels and limitations

Labels were made with AI assistance: Gemini labeled all pairs and both team members checked them; a label audit with two further AI annotators (Claude and ChatGPT) found that only 60% of the different_wording labels held up, so all 698 were re-checked and 304 changed. An independent 50-pair human pilot reached Cohen's kappa 0.96. The data are mostly English IT postings and US resumes. The app is a writing aid, not a hiring tool.

## About

Text Mining course project (DTSC6008001), BINUS University, 2026. Code released under the MIT License (see `LICENSE`).
Third-party data (job postings and resumes) belongs to their owners and is not included.
