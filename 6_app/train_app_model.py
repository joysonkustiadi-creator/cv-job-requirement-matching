"""Trains the final Model 2 for the app on ALL 2,998 labeled pairs and saves it as plain arrays.

    python 6_app/train_app_model.py
    python 6_app/calibrate_app_model.py     # then refit the confidence calibration for the new weights

The evaluation in notebooks 06/07 used only the training split; once the setting was chosen there
(hidden 256, alpha 0.001), the deployed model is refit on every labeled pair, which is standard practice.
Saved files (no pickles, so any scikit-learn version can run the app):
  6_app/model/m2_weights.npz   MLP weights, feature scaler, class order
  6_app/model/vectorizers.json TF-IDF vocabularies and IDF weights (no training sentences)
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the Code folder
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "6_app"))
os.chdir(ROOT)

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from features import embedding_pair_matrix, fit_vectorizers, lexical_features, save_vectorizers
from job_fields import TARGET_FIELDS
from modeling import LABELS, oversample
from pairing import assign_requirement_pool, encode_cached, sample_requirements

SEED, HIDDEN, ALPHA = 42, 256, 1e-3              # the setting chosen by cross-validation in notebooks 06/07
OUT = ROOT / "6_app" / "model"


def cache_only(texts):
    raise RuntimeError("embedding not cached: run notebook 04 first")


data = pd.read_csv("data/processed/labeled_pairs.csv", encoding="utf-8-sig")
data = data[data["label"].isin(LABELS)].reset_index(drop=True)
req = pd.read_csv("data/processed/requirements.csv", encoding="utf-8-sig")
sents = pd.read_csv("data/processed/cv_sentences.csv", encoding="utf-8-sig")
sample = sample_requirements(req, TARGET_FIELDS, 100, SEED)
sample = assign_requirement_pool(sample, 0.2 if (sents["cv_source"] == "volunteer").any() else 0.0, SEED)
R = encode_cached(cache_only, sample["requirement_text"].tolist(), Path("data/interim/emb_requirements.npz"))
S = encode_cached(cache_only, sents["text"].tolist(), Path("data/interim/emb_sentences.npz"))
r_pos = {r: i for i, r in enumerate(sample["requirement_id"])}
s_pos = {s: i for i, s in enumerate(sents["sentence_id"])}

texts = pd.concat([data["requirement_text"], data["text"]]).astype(str).tolist()
word, char = fit_vectorizers(texts)
lex = lexical_features(data["requirement_text"], data["text"], word, char)
scaler = StandardScaler().fit(lex)
emb = embedding_pair_matrix(R[data["requirement_id"].map(r_pos).to_numpy()], S[data["sentence_id"].map(s_pos).to_numpy()])
X = np.hstack([emb, scaler.transform(lex)])
Xo, yo = oversample(X, data["label"].to_numpy(), SEED)
mlp = MLPClassifier(hidden_layer_sizes=(HIDDEN,), alpha=ALPHA, learning_rate_init=1e-3, batch_size=64, early_stopping=True,
                    validation_fraction=0.15, n_iter_no_change=8, max_iter=200, random_state=SEED).fit(Xo, yo)

OUT.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT / "m2_weights.npz", W1=mlp.coefs_[0], b1=mlp.intercepts_[0], W2=mlp.coefs_[1], b2=mlp.intercepts_[1],
                    scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, classes=np.array(mlp.classes_))
save_vectorizers(word, char, OUT / "vectorizers.json")      # vocabularies + IDF only, no training sentences
(OUT / "model_info.json").write_text(json.dumps({
    "trained_on_pairs": len(data), "label_counts": data["label"].value_counts().to_dict(), "hidden": HIDDEN, "alpha": ALPHA,
    "seed": SEED, "epochs_run": int(mlp.n_iter_), "encoder": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "test_macro_f1_of_this_setting": 0.664}, indent=2), encoding="utf-8")

# check: the numpy forward pass used by the app gives the same probabilities as scikit-learn
relu = lambda z: np.maximum(z, 0)
logits = relu(X @ mlp.coefs_[0] + mlp.intercepts_[0]) @ mlp.coefs_[1] + mlp.intercepts_[1]
P = np.exp(logits - logits.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
assert np.allclose(P, mlp.predict_proba(X), atol=1e-6), "numpy forward pass does not match"
print(f"trained on {len(data)} pairs ({mlp.n_iter_} epochs); training accuracy {(mlp.predict(X) == data['label']).mean():.3f}")
print("saved", *sorted(p.name for p in OUT.iterdir()))
