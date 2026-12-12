# Same Skill, Different Words: demo app

Paste job requirements (one per line) and a CV. For each requirement the app shows whether the CV
shows the skill (**Match**), shows it in other words (**Match, different wording**) or does not
(**No evidence**), with the best evidence sentence.

Model 2 of the Text Mining AOL project (DTSC6008001): frozen `paraphrase-multilingual-mpnet-base-v2`
embeddings + word-overlap features + a small MLP, refit on all 2,998 labeled pairs.
Test macro-F1 of this setting on unseen CVs: 0.664.

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `matcher.py` | Splits requirements and CV text, scores every pair, keeps the best evidence per requirement |
| `features.py` | Feature code copied from the project's `src/modeling.py` |
| `model/` | MLP weights, scaler and class order as plain arrays (no pickles); TF-IDF vocabularies and IDF weights (no training sentences) |
| `train_app_model.py` | Rebuilds `model/` from the project data (only needed inside the full project) |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The first check downloads the sentence encoder (about 1.1 GB) once.

## Deploy on Streamlit Community Cloud (free)

1. Put the contents of this folder in a GitHub repository (the app needs nothing else from the project).
2. On share.streamlit.io, sign in with GitHub, click **Create app**, choose the repository, branch `main`
   and main file `app.py`, then **Deploy**.
3. The first start installs the packages and downloads the encoder (several minutes); later visits are faster.
   An app with no visitors for a while goes to sleep and wakes when someone opens it.
