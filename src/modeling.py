"""Shared code for notebooks 05 (labels) and 06 (models + evaluation).

Model 1 (baseline, word matching): TF-IDF of both sentences -> pair features -> Logistic Regression,
         and a Gradient Boosting variant on word-overlap features.
Model 2 (meaning): frozen multilingual sentence encoder (embeddings cached by notebook 04) ->
         [u, v, |u-v|, u*v] (+ optional word-overlap features, for the ablation) -> small neural network (MLP).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, f1_score

LABELS = ["match", "different_wording", "no_evidence"]
SHEETS = {"blind_A.xlsx": ("blind", "A"), "blind_B.xlsx": ("blind", "B"),
          "assisted_A.xlsx": ("assisted", "A"), "assisted_B.xlsx": ("assisted", "B")}


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def read_sheets(label_dir: Path) -> pd.DataFrame:
    rows = []
    for name, (set_, who) in SHEETS.items():
        d = pd.read_excel(Path(label_dir) / name, sheet_name="labels", dtype=str).fillna("")
        d["set"], d["labeler"] = set_, who
        rows.append(d[["pair_id", "set", "labeler", "ai_label", "label", "checked", "comment"]])
    s = pd.concat(rows, ignore_index=True)
    s["label"] = s["label"].str.strip()
    s["checked"] = s["checked"].str.strip().str.lower().eq("yes")
    return s


def final_labels(sheets: pd.DataFrame, adjudication: Path = None, provisional: bool = False) -> pd.DataFrame:
    """One final label per pair.
    assisted: the checker's label (only checked rows, unless provisional).
    blind: both labelers' labels if they agree; a disagreement takes `final_label` from the adjudication
           sheet (both labelers decide together). provisional=True uses unchecked rows too (for testing code)."""
    s = sheets if provisional else sheets[sheets["checked"]]
    s = s[s["label"].isin(LABELS)]
    a = s[s["set"] == "assisted"][["pair_id", "label", "ai_label"]].assign(label_source="checked_by_one")
    b = s[s["set"] == "blind"].pivot_table(index="pair_id", columns="labeler", values="label", aggfunc="first")
    ai = sheets[sheets["set"] == "blind"].drop_duplicates("pair_id").set_index("pair_id")["ai_label"]
    b = b.reindex(columns=["A", "B"]).dropna()
    agree = b[b["A"] == b["B"]]
    blind = pd.DataFrame({"pair_id": agree.index, "label": agree["A"].values, "label_source": "both_agree"})
    if adjudication is not None and Path(adjudication).exists():
        adj = pd.read_excel(adjudication, dtype=str).fillna("")
        adj = adj[adj["final_label"].isin(LABELS) & adj["pair_id"].isin(b.index[b["A"] != b["B"]])]
        blind = pd.concat([blind, pd.DataFrame({"pair_id": adj["pair_id"], "label": adj["final_label"],
                                                "label_source": "adjudicated"})])
    blind["ai_label"] = blind["pair_id"].map(ai)
    return pd.concat([a, blind], ignore_index=True)


def kappa_blind(sheets: pd.DataFrame, provisional: bool = False):
    s = sheets[(sheets["set"] == "blind") & sheets["label"].isin(LABELS)]
    if not provisional:
        s = s[s["checked"]]
    b = s.pivot_table(index="pair_id", columns="labeler", values="label", aggfunc="first").reindex(columns=["A", "B"]).dropna()
    if len(b) == 0:
        return np.nan, 0, b
    return cohen_kappa_score(b["A"], b["B"], labels=LABELS), len(b), b


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
STOP = set("a an the and or of to in on for with as at by from is are be this that it its your our we you "
           "their they will can may must should such e.g etc using use used including within across "
           "dan atau di ke dari yang untuk dengan pada".split())


def _content_tokens(t):
    return {w for w in re.findall(r"[a-z0-9+#.]+", str(t).lower()) if w not in STOP and len(w) > 1}


def lexical_features(req, cv, word_vec, char_vec) -> np.ndarray:
    """Word-overlap signals: TF-IDF cosine (words and character n-grams), Jaccard, shared tokens, lengths."""
    rw, cw = word_vec.transform(req), word_vec.transform(cv)
    rc, cc = char_vec.transform(req), char_vec.transform(cv)
    cos_w = np.asarray(rw.multiply(cw).sum(axis=1)).ravel()
    cos_c = np.asarray(rc.multiply(cc).sum(axis=1)).ravel()
    feats = []
    for a, b in zip(req, cv):
        ta, tb = _content_tokens(a), _content_tokens(b)
        inter = len(ta & tb)
        feats.append([inter, inter / max(1, len(ta | tb)), inter / max(1, len(ta)),
                      np.log1p(len(str(a).split())), np.log1p(len(str(b).split()))])
    return np.column_stack([cos_w, cos_c, np.array(feats)])


def fit_vectorizers(texts):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words=sorted(STOP),
                           token_pattern=r"(?u)\b[\w+#.]*\w[\w+#]*\b").fit(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2).fit(texts)
    return word, char


def tfidf_pair_matrix(req, cv, word_vec) -> sparse.csr_matrix:
    """Model 1 input: [r, c, r*c, |r-c|] built from the TF-IDF vectors of the two sentences."""
    r, c = word_vec.transform(req), word_vec.transform(cv)
    return sparse.hstack([r, c, r.multiply(c), abs(r - c)]).tocsr()


def embedding_pair_matrix(u, v) -> np.ndarray:
    """Model 2 input: [u, v, |u-v|, u*v] from frozen sentence embeddings."""
    return np.hstack([u, v, np.abs(u - v), u * v]).astype(np.float32)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def macro_f1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def cluster_bootstrap(y, preds: dict, groups, n=1000, seed=42):
    """95% CIs by resampling whole CVs (pairs from one CV are not independent).
    preds: {model_name: predictions}. Also returns the CI of each model minus the first one."""
    rng = np.random.default_rng(seed)
    y, groups = np.asarray(y), np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    names = list(preds)
    scores = {m: [] for m in names}
    for _ in range(n):
        idx = np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        for m in names:
            scores[m].append(macro_f1(y[idx], np.asarray(preds[m])[idx]))
    out = []
    base = np.array(scores[names[0]])
    for m in names:
        s = np.array(scores[m])
        row = {"model": m, "macro_f1": macro_f1(y, preds[m]), "ci_low": np.percentile(s, 2.5), "ci_high": np.percentile(s, 97.5)}
        if m != names[0]:
            d = s - base
            row.update({f"diff_vs_{names[0]}": row["macro_f1"] - macro_f1(y, preds[names[0]]),
                        "diff_ci_low": np.percentile(d, 2.5), "diff_ci_high": np.percentile(d, 97.5)})
        out.append(row)
    return pd.DataFrame(out)


def oversample(X, y, seed=42):
    """Random oversampling of the smaller classes (MLP has no class weights)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    idx = []
    for lab, c in counts.items():
        li = np.where(y == lab)[0]
        idx.append(li)
        if c < counts.max():
            idx.append(rng.choice(li, size=counts.max() - c, replace=True))
    idx = rng.permutation(np.concatenate(idx))
    return X[idx], y[idx]
