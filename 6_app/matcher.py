"""Model 2 at prediction time: split a CV into sentences, score every (requirement, CV sentence) pair,
and keep the best evidence sentence for each requirement."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from features import embedding_pair_matrix, lexical_features, load_vectorizers

MODEL_DIR = Path(__file__).resolve().parent / "model"
ENCODER = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
VERDICT = {"match": "Match", "different_wording": "Match, different wording", "no_evidence": "No evidence"}
CONTACT = re.compile(r"@|https?://|www\.|\+?\d[\d\s().-]{7,}\d")


def split_requirements(text):
    lines = [re.sub(r"^\s*(?:[-*•+>]|\d+[.)])\s*", "", l).strip() for l in str(text).splitlines()]
    return [l for l in lines if len(l.split()) >= 2]


def split_cv(text):
    """One evidence sentence per line or sentence; drops headings, contact details and fragments."""
    out = []
    for line in str(text).splitlines():
        line = re.sub(r"^\s*(?:[-*•+>]|\d+[.)])\s*", "", line).strip()
        for s in re.split(r"(?<=[.;!?])\s+(?=[A-Z0-9])", line):
            s = s.strip(" .;")
            if len(s.split()) < 3 or CONTACT.search(s) or (s.isupper() and len(s.split()) <= 4):
                continue
            out.append(s)
    return list(dict.fromkeys(out))          # remove duplicates, keep order


class Matcher:
    def __init__(self, encode=None):
        w = np.load(MODEL_DIR / "m2_weights.npz", allow_pickle=False)
        self.W1, self.b1, self.W2, self.b2 = w["W1"], w["b1"], w["W2"], w["b2"]
        self.mean, self.scale, self.classes = w["scaler_mean"], w["scaler_scale"], [str(c) for c in w["classes"]]
        self.word, self.char = load_vectorizers(MODEL_DIR / "vectorizers.json")
        self._encode = encode                # injectable for tests; the real encoder loads on first use

    def encode(self, texts):
        if self._encode is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(ENCODER)
            self._encode = lambda t: model.encode(list(t), batch_size=64, normalize_embeddings=True)
        return np.asarray(self._encode(texts), dtype=np.float32)

    def proba(self, req_texts, cv_texts, R, S):
        lex = (lexical_features(req_texts, cv_texts, self.word, self.char) - self.mean) / self.scale
        X = np.hstack([embedding_pair_matrix(R, S), lex])
        logits = np.maximum(X @ self.W1 + self.b1, 0) @ self.W2 + self.b2
        P = np.exp(logits - logits.max(1, keepdims=True))
        return P / P.sum(1, keepdims=True)

    def match(self, requirements, cv_sentences):
        """Returns one row per requirement: verdict, best evidence sentence and class probabilities."""
        R, S = self.encode(requirements), self.encode(cv_sentences)
        i, j = np.meshgrid(np.arange(len(requirements)), np.arange(len(cv_sentences)), indexing="ij")
        i, j = i.ravel(), j.ravel()
        P = self.proba([requirements[k] for k in i], [cv_sentences[k] for k in j], R[i], S[j])
        ne = self.classes.index("no_evidence")
        rows = []
        for r, req in enumerate(requirements):
            idx = np.where(i == r)[0]
            best = idx[np.argmax(1 - P[idx, ne])]          # the sentence most likely to be evidence
            label = self.classes[int(np.argmax(P[best]))]
            p = dict(zip(self.classes, P[best]))
            rows.append({"Requirement": req, "Verdict": VERDICT[label],
                         "Best CV evidence": cv_sentences[j[best]] if label != "no_evidence" else "",
                         "Confidence": f"{p[label]:.0%}", "_label": label,
                         "_closest": cv_sentences[j[best]], "_p_evidence": 1 - p["no_evidence"]})
        return pd.DataFrame(rows)
