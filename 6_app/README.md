# Same Skill, Different Words: demo app

Paste job requirements (one per line) and a CV. For each requirement the app shows whether the CV
shows the skill (**Match**), shows it in other words (**Match, different wording**) or does not
(**No evidence**), with the best evidence sentence. When the model says no evidence but its closest sentence is still
fairly likely to be evidence, the requirement is shown as **Possible evidence, check it**, and the three closest sentences
are listed for every requirement. Confidence values are calibrated (temperature scaling, fitted on training folds only);
the model's verdicts themselves are unchanged.

Model 2 of the Text Mining AOL project (DTSC6008001): frozen `paraphrase-multilingual-mpnet-base-v2`
embeddings + word-overlap features + a small MLP, refit on all 2,998 labeled pairs.
Test macro-F1 of this setting on unseen CVs: 0.664.

| File | Purpose |
| --- | --- |
| `app.py` | Entry point: page config, styling and navigation between the three pages |
| `app_pages/overview.py` | Overview: the problem, the three classes with examples, link to the checker |
| `app_pages/how_it_works.py` | Pipeline, model comparison (read from `../results/`), figures, tech stack, limitations |
| `app_pages/cv_checker.py` | The CV Checker: paste requirements and a CV, see the evidence per requirement |
| `shared.py` | Code used by every page: the cached model loader, paths to `../results/`, class colours, CSS |
| `matcher.py` | Splits requirements and CV text, scores every pair, keeps the best evidence per requirement |
| `features.py` | Feature code copied from the project's `src/modeling.py` |
| `model/` | MLP weights, scaler and class order as plain arrays (no pickles); TF-IDF vocabularies and IDF weights (no training sentences) |
| `train_app_model.py` | Rebuilds `model/` from the project data (only needed inside the full project) |
| `calibrate_app_model.py` | Fits `model/calibration.json` (confidence temperature and the "possible evidence" threshold) by cross-validation on the training split only; re-run after `train_app_model.py` |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The first check downloads the sentence encoder (about 1.1 GB) once.

## Deployment

Live at https://cv-job-requirement-matching.streamlit.app (Streamlit Community Cloud). Settings: repository
`joysonkustiadi-creator/cv-job-requirement-matching`, branch `main`, main file `6_app/app.py`, Python 3.11.
Community Cloud installs `6_app/requirements.txt` because it sits next to the main file. Each push to `main` redeploys the app.
