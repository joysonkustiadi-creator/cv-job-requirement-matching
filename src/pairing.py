"""
Candidate pair generation for labeling.

Why not pair every requirement with every CV sentence? Almost all such pairs are obvious
"no evidence yet" cases, so we would spend labeling time on easy negatives and get very few
"match" / "match with different wording" examples. Instead, for each requirement we take:

- k_tfidf  sentences with the highest TF-IDF cosine (shared words -> likely "match")
- k_emb    sentences with the highest embedding cosine, not already picked
           (similar meaning, different words -> likely "different wording")
- k_random random sentences (mostly easy "no evidence yet")

Each pick comes from a DIFFERENT CV, so one CV cannot dominate a requirement.
candidate_source and both scores are saved for later analysis (selection bias), but they are
NOT shown to the labelers, so they cannot anchor on them.

Note: the TF-IDF here is only a search tool for picking candidates. Model 1 later fits its
own TF-IDF on the training folds only.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

INDONESIAN_STOPWORDS = set("""yang dan di ke dari untuk dengan pada dalam atau adalah ini itu sebagai juga akan
dapat bisa memiliki mampu serta oleh para secara tersebut agar karena bagi hingga sampai telah sudah sedang
baik minimal min""".split())
CANDIDATE_STOPWORDS = sorted(ENGLISH_STOP_WORDS | INDONESIAN_STOPWORDS)


# ---------------------------------------------------------------------------
# Requirement sampling
# ---------------------------------------------------------------------------
def primary_field(job_fields: str, fields: list):
    for f in str(job_fields).split(";"):
        if f in fields:
            return f
    return None


def sample_requirements(req: pd.DataFrame, fields: list, per_field: int, seed: int) -> pd.DataFrame:
    """Same number of requirements per field (or all of them if a field has fewer).
    Balancing here is what fixes the field imbalance of the raw postings."""
    req = req.copy()
    req["field"] = req["job_fields"].apply(lambda s: primary_field(s, fields))
    req = req[req["field"].notna()]
    parts = [g.sample(min(per_field, len(g)), random_state=seed) for _, g in req.groupby("field")]
    return pd.concat(parts).reset_index(drop=True)


def assign_requirement_pool(req: pd.DataFrame, volunteer_share: float, seed: int) -> pd.DataFrame:
    """Reserve a share of requirements (per field) for the volunteer test set only.
    A requirement never appears with both public and volunteer CVs, so the volunteer test
    measures generalisation to unseen requirements AND unseen CVs."""
    req = req.copy()
    req["pool"] = "public"
    rng = np.random.default_rng(seed)
    for _, idx in req.groupby("field").groups.items():
        idx = np.array(list(idx))
        n = int(round(len(idx) * volunteer_share))
        req.loc[rng.choice(idx, size=n, replace=False), "pool"] = "volunteer"
    return req


# ---------------------------------------------------------------------------
# Embeddings (optional)
# ---------------------------------------------------------------------------
def load_encoder(model_name: str):
    """Returns encode(list_of_texts) -> normalised numpy array. The model is loaded only when
    something actually has to be encoded, so a run whose embeddings are all cached needs neither
    the model download nor sentence-transformers."""
    state = {}

    def encode(texts):
        if "model" not in state:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("Run: pip install sentence-transformers   (then run the notebook again)") from e
            state["model"] = SentenceTransformer(model_name)
        return state["model"].encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    return encode


def encode_cached(encode, texts, cache_path: Path):
    """Embedding thousands of sentences on CPU is slow; cache the result keyed by the texts."""
    key = hashlib.md5("\n".join(texts).encode("utf-8")).hexdigest()
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        if str(data["key"]) == key:
            return data["emb"]
    emb = np.asarray(encode(texts), dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, emb=emb, key=np.array(key))
    return emb


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------
def _top_distinct(scores, cv_ids, k, taken_sent, taken_cv, min_score=1e-9):
    picks = []
    for j in np.argsort(-scores):
        if len(picks) >= k or scores[j] < min_score:
            break
        if j in taken_sent or cv_ids[j] in taken_cv:
            continue
        picks.append(j)
        taken_sent.add(j)
        taken_cv.add(cv_ids[j])
    return picks


def generate_pairs(req: pd.DataFrame, sents: pd.DataFrame, k_tfidf: int, k_emb: int, k_random: int,
                   seed: int, req_emb=None, sent_emb=None, k_emb_low: int = 0,
                   low_overlap_max: float = 0.05) -> pd.DataFrame:
    """req: requirement_id, requirement_text   sents: sentence_id, cv_id, text
    req_emb / sent_emb: normalised embedding matrices in the same row order (or None).
    k_emb_low: extra embedding candidates taken only among sentences that share (almost) no words
    with the requirement (TF-IDF score <= low_overlap_max). Same meaning + different words is exactly
    the 'different_wording' class, which the plain candidates rarely produce."""
    rng = np.random.default_rng(seed)
    sents = sents.reset_index(drop=True)
    # Stopwords are removed so shared function words ("in", "and", "dan") do not create fake overlap.
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                          stop_words=CANDIDATE_STOPWORDS, token_pattern=r"(?u)\b[\w+#.]*\w[\w+#]*\b")
    vec.fit(pd.concat([req["requirement_text"], sents["text"]]))
    r_t, s_t = vec.transform(req["requirement_text"]), vec.transform(sents["text"])
    cv_ids = sents["cv_id"].to_numpy()
    use_emb = req_emb is not None and sent_emb is not None and k_emb > 0

    rows = []
    for i, r in enumerate(req.itertuples(index=False)):
        tf_scores = (r_t[i] @ s_t.T).toarray().ravel()
        emb_scores = sent_emb @ req_emb[i] if use_emb else np.full(len(sents), np.nan)
        taken_sent, taken_cv, picks = set(), set(), []
        picks += [(j, "tfidf") for j in _top_distinct(tf_scores, cv_ids, k_tfidf, taken_sent, taken_cv)]
        if use_emb:
            picks += [(j, "embedding") for j in _top_distinct(emb_scores, cv_ids, k_emb, taken_sent, taken_cv, -1.0)]
            if k_emb_low > 0:
                low = np.where(tf_scores <= low_overlap_max, emb_scores, -np.inf)
                picks += [(j, "embedding_low_overlap")
                          for j in _top_distinct(low, cv_ids, k_emb_low, taken_sent, taken_cv, -1.0)]
        chosen_cvs = set()
        for j in rng.permutation(len(sents)):
            if len(chosen_cvs) >= k_random:
                break
            if j in taken_sent or cv_ids[j] in taken_cv or cv_ids[j] in chosen_cvs:
                continue
            chosen_cvs.add(cv_ids[j])
            picks.append((j, "random"))
        for j, src in picks:
            rows.append({"requirement_id": r.requirement_id, "sentence_id": sents.at[j, "sentence_id"],
                         "candidate_source": src, "tfidf_score": round(float(tf_scores[j]), 4),
                         "emb_score": round(float(emb_scores[j]), 4) if use_emb else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Labeling sheets
# ---------------------------------------------------------------------------

LABELS = ["match", "different_wording", "no_evidence"]


def assign_blind_by_cv(pairs: pd.DataFrame, blind_share: float, seed: int) -> pd.DataFrame:
    """Two sets with different jobs:
    - 'blind'   : whole CVs (about blind_share of the public pairs). Both people label every pair
                  alone, with NO AI suggestion. Used for Cohen's kappa and as the final TEST set.
    - 'assisted': all other public pairs. An AI suggests a label, one person checks it (A or B).
                  Used for training and tuning.
    Choosing whole CVs keeps every sentence of a test CV out of training (split by CV).
    Volunteer-pool pairs (if any) are a separate test set, labeled blind by both."""
    rng = np.random.default_rng(seed)
    p = pairs.copy()
    public = p["pool"].eq("public")
    target = blind_share * public.sum()
    per_cv = p[public].groupby("cv_id").size()
    blind_cvs, n = set(), 0
    for cv in rng.permutation(per_cv.index.to_numpy()):
        if n >= target:
            break
        blind_cvs.add(cv)
        n += per_cv[cv]
    p["set"] = np.where(~public, "volunteer_test", np.where(p["cv_id"].isin(blind_cvs), "blind", "assisted"))
    p = p.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assisted = p["set"].eq("assisted")
    p["labeler"] = "both"
    p.loc[assisted, "labeler"] = ["A" if i % 2 == 0 else "B" for i in range(int(assisted.sum()))]
    return p


def write_labeling_xlsx(sheet: pd.DataFrame, path, cols=None) -> None:
    """Excel version of a labeling sheet: text stored as plain text (Excel cannot turn '+ ...' into
    a formula), a dropdown with the three labels, wrapped columns and a frozen header row."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    cols = cols or ["pair_id", "requirement", "cv_sentence", "label", "comment"]
    ws.append(cols)
    for row in sheet[cols].itertuples(index=False):
        ws.append([("" if pd.isna(v) else str(v)) for v in row])
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.data_type = "s"                      # never a formula
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    from openpyxl.utils import get_column_letter
    widths = {"pair_id": 10, "requirement": 55, "cv_sentence": 55, "ai_label": 18, "ai_reason": 35,
              "label": 18, "checked": 10, "comment": 30, "label_A": 18, "label_B": 18, "final_label": 18}
    for i, c in enumerate(cols):
        ws.column_dimensions[get_column_letter(i + 1)].width = widths.get(c, 20)
    ws.freeze_panes = "A2"
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Label", error="Choose one of the three labels.")
    ws.add_data_validation(dv)
    for c in ("ai_label", "label", "final_label"):
        if c in cols:
            letter = get_column_letter(cols.index(c) + 1)
            dv.add(f"{letter}2:{letter}{ws.max_row}")
    if "checked" in cols:
        yes = DataValidation(type="list", formula1='"yes"', allow_blank=True)
        ws.add_data_validation(yes)
        letter = get_column_letter(cols.index("checked") + 1)
        yes.add(f"{letter}2:{letter}{ws.max_row}")
    wb.save(path)


