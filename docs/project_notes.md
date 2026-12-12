# CV and Job Matching — Text Mining AOL (DTSC6008001)

Sentence-pair classification: given one **job requirement** and one **CV sentence**, predict
`match`, `different_wording` or `no_evidence`.
Model 1: TF-IDF + Logistic Regression / Gradient Boosting (baseline).
Model 2: frozen multilingual sentence encoder (`paraphrase-multilingual-mpnet-base-v2`) + small MLP head.

> Team: _add names and NIMs_ · Lecturer approval of the dataset plan: _add date_

## Folder structure

Each folder is one step of the workflow; run them in number order. Notebooks and scripts can be opened from their own folder: their first lines switch to the `Code` folder and load the shared modules from `src/`.

```
Code/
├── src/                     shared modules: text_utils, job_fields, job_sources, cv_sources, pairing, modeling
├── 1_data_collection/       scrape_kalibrr.py, fetch_headcount.py, measure_headcount.py
├── 2_preprocessing/         02_build_requirements.ipynb, 03_build_cv_sentences.ipynb
├── 3_pairs_and_labeling/    04_candidate_pairs.ipynb, ai_label.py, 05_labels.ipynb, audit_labels.py
├── 4_eda/                   05b_eda.ipynb
├── 5_modeling/              06_models.ipynb, 07_improvements.ipynb
├── 6_app/                   demo web app (Streamlit): app.py, matcher.py, model/ — deployable to Streamlit Community Cloud
├── data/                    raw/ → interim/ → processed/ (labeled_pairs.csv is the final dataset)
├── labeling/                labeling sheets, pilot labels, audit sheets
├── results/                 metrics, predictions and figures (before_relabel/ = results on the original labels)
├── run_pipeline.py          runs notebooks 02 → 03 → 04 in one command (run it from the Code folder)
└── requirements.txt
```

## Repository structure

| Path | What it is |
|---|---|
| `1_data_collection/scrape_kalibrr.py` | Collected Kalibrr job postings (search API, robots.txt checked, polite delays). Frozen. |
| `1_data_collection/fetch_headcount.py` | Pulls job postings **with descriptions** from the Headcount Labs API (key in an environment variable). |
| `1_data_collection/measure_headcount.py` | Small sample run used to decide whether Headcount was usable per field (see *Data sources*). |
| `src/job_fields.py` | Rules that map a job title to one of the 5 target fields. |
| `src/text_utils.py` | All cleaning rules (requirement sections, line types, CV lines, masking contact details). |
| `src/job_sources.py` | Loads every job source into one table. |
| `src/cv_sources.py` | Loads public resumes; anonymises volunteer CVs. |
| `src/pairing.py` | Chooses requirement–CV-sentence pairs to label; builds the two labeling sheets. |
| `2_preprocessing/02_build_requirements.ipynb` | All job sources → `data/processed/requirements.csv` |
| `2_preprocessing/03_build_cv_sentences.ipynb` | Public + volunteer CVs → `data/processed/cv_sentences.csv` |
| `3_pairs_and_labeling/04_candidate_pairs.ipynb` | Pairs to label → `labeling/blind_A.xlsx`, `blind_B.xlsx` (same ~600 test pairs, labeled alone without AI) and `labeling/assisted_A.xlsx`, `assisted_B.xlsx` (AI suggests, a person checks) |
| `run_pipeline.py` | Runs notebooks 02 → 03 → 04 in one command |
| `3_pairs_and_labeling/ai_label.py` | AI initial annotation with Gemini (prompt, model and every answer saved in `data/interim/ai_labels/`); people then verify each row |

## Data sources

| Source | How it was collected | Used for | In this repo |
|---|---|---|---|
| Kalibrr | `1_data_collection/scrape_kalibrr.py` (public search API) | job requirements | `data/raw/kalibrr_jobs.jsonl` |
| Headcount Labs | official API, free tier (`1_data_collection/fetch_headcount.py`) | job requirements | `data/raw/headcount_jobs.jsonl` |
| Kaggle *Resume Dataset* (snehaanbhawal/resume-dataset) | manual download | CV sentences (train/dev) | **no** — download `Resume.csv` into `data/raw/resumes/` |
| Volunteer CVs (8–10, with consent) | collected by the team, anonymised | held-out CV test set | **never** |

Headcount check (22 Nov 2026, 200-job sample, `1_data_collection/measure_headcount.py`): many postings have no description
(`source_omitted` / `extraction_failed`), and one job board dominated the "software engineer" results.
Full pull: 1,244 jobs with descriptions, 322 duplicate postings removed in `src/job_sources.py`.

## How to run

All commands from this folder (the one that contains `data/`).

```powershell
pip install -r requirements.txt
# optional, only to refresh Headcount data:
$env:HEADCOUNTLABS_API_KEY = "your-key"     # never put the key in a file
python 1_data_collection/fetch_headcount.py
```
Then run all notebooks in order with one command (each notebook is saved with its outputs):

```powershell
python run_pipeline.py        # 02 -> 03 -> 04
python run_pipeline.py 04     # only one notebook
```
Notebook 03 needs `data/raw/resumes/Resume.csv`; volunteer CVs go in `data/raw/cv_volunteer/` and the
names to mask in `data/private/volunteer_names.csv`. Read every anonymised file before setting
`VOLUNTEER_REVIEWED = True`.

## Privacy

Volunteer CVs, the name list, the anonymised CVs and the labeling sheets are excluded by `.gitignore`
and must not be shared or zipped. Keep this repository **private** (job texts belong to the employers
and the data sources' terms apply).

## Status

- [x] Job data collected (Kalibrr, Headcount)
- [x] Data pipeline (notebooks 02–04)
- [ ] Public resume dataset checked (category counts)
- [ ] Volunteer CVs collected and anonymised
- [ ] Labeling (codebook, two labelers, Cohen's kappa)
- [ ] Model 1, Model 2, evaluation, error analysis
- [ ] Report, video, AI use declaration

## Round 2: improvements
| File | What it does |
|---|---|
| `3_pairs_and_labeling/audit_labels.py` | Blind audit of the AI-assisted labels: `make` builds `labeling/audit/audit_A.xlsx` / `audit_B.xlsx` (150 pairs, AI label hidden), `score` reports human-human kappa and how often humans confirm each AI label |
| `4_eda/05b_eda.ipynb` | Exploratory data analysis after labeling: sources and fields, sentence lengths, frequent words per field, class balance, labels by candidate source and field, similarity scores by label, data-quality checks. Figures in `results/eda_*.png` |
| `5_modeling/07_improvements.ipynb` | Learning curve, wider grids, seed averaging and decision bias (all chosen on CV), one test evaluation, leave-one-field-out again. Results in `results/improve_*.csv`, `learning_curve.png`, `test_predictions_round2.csv` (about 50 min on 2 CPU cores, faster on more) |

### Label audit and correction (round 2)
* `python 3_pairs_and_labeling/audit_labels.py second`: a second AI annotator (Claude) labeled the 150 audit pairs without seeing Gemini's labels; the 71 disagreements were decided by a third AI tool (`labeling/audit/audit_disagreements.xlsx`). Result: Gemini's `match` 92% and `no_evidence` 100% confirmed, `different_wording` only 60% (threshold set in advance: 80%). Summary in `results/label_audit_*.csv`.
* Because of that, all 698 `different_wording` pairs were re-checked (`data/interim/audit/dw_relabel.csv`: the 100 audited pairs get the 3-AI majority label, the other 598 were relabeled by the second annotator). Notebook 05 applies it and keeps the original label in `label_round1`; 304 labels changed (`different_wording` 698 → 394).
* `results/before_relabel/` keeps all results computed on the original labels.
* Check of the second annotator against the independent human pilot (50 pairs): 88–90% agreement, kappa 0.78–0.81 (`results/pilot_second_annotator_check.csv`). Note: the pilot sheets use pair IDs from an older version of `pairs_master.csv`.
