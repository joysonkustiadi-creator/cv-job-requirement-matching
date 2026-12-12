"""Feature code for the app: an exact copy of the Model 2 feature functions in src/modeling.py,
so the deployed app needs no other project file."""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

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


def embedding_pair_matrix(u, v) -> np.ndarray:
    """Model 2 input: [u, v, |u-v|, u*v] from frozen sentence embeddings."""
    return np.hstack([u, v, np.abs(u - v), u * v]).astype(np.float32)


def _word_vectorizer(**kw):
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=sorted(STOP),
                           token_pattern=r"(?u)\b[\w+#.]*\w[\w+#]*\b", **kw)


def _char_vectorizer(**kw):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, **kw)


def save_vectorizers(word, char, path):
    """Stores only the fitted vocabularies and IDF weights (n-grams and numbers, no sentences)."""
    blob = {name: {"vocabulary": {t: int(i) for t, i in v.vocabulary_.items()}, "idf": v.idf_.tolist()}
            for name, v in (("word", word), ("char", char))}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False)


def load_vectorizers(path):
    with open(path, encoding="utf-8") as f:
        blob = json.load(f)
    out = []
    for name, make in (("word", _word_vectorizer), ("char", _char_vectorizer)):
        v = make(vocabulary=blob[name]["vocabulary"])
        v.idf_ = np.asarray(blob[name]["idf"])
        out.append(v)
    return tuple(out)
