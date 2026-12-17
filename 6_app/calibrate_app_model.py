"""Fits two app settings from cross-validation on the TRAINING split only (the 603 test pairs are never used):

  1. a temperature T that calibrates the confidence values (temperature scaling), and
  2. a threshold on P(evidence) for the "Possible evidence, check it" state.

    python 6_app/calibrate_app_model.py

How: 5-fold GroupKFold by CV on the 2,395 training pairs. In each fold the exact app pipeline
(vectorizers, scaler, oversampling, MLP with hidden 256 and alpha 0.001) is fitted on four folds and
predicts the fifth, which gives an out-of-fold probability for every training pair.
- T minimises the log-loss of softmax(log p / T) on those predictions. Dividing by T changes how sure the
  model sounds, never which class it picks, so every verdict stays the same.
- The threshold is the P(evidence) cut-off that best separates real evidence from no evidence among the pairs
  the model calls "no evidence" (highest F1 on the out-of-fold predictions).
Run it again whenever train_app_model.py is re-run. Result: 6_app/model/calibration.json (numbers only).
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
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from features import embedding_pair_matrix, fit_vectorizers, lexical_features
from job_fields import TARGET_FIELDS
from modeling import LABELS, oversample
from pairing import assign_requirement_pool, encode_cached, sample_requirements

SEED, HIDDEN, ALPHA = 42, 256, 1e-3              # same setting as train_app_model.py
OUT = ROOT / "6_app" / "model" / "calibration.json"


def cache_only(texts):
    raise RuntimeError("embedding not cached: run notebook 04 first")


data = pd.read_csv("data/processed/labeled_pairs.csv", encoding="utf-8-sig")
data = data[data["label"].isin(LABELS) & data["split"].eq("train")].reset_index(drop=True)   # training split only
req = pd.read_csv("data/processed/requirements.csv", encoding="utf-8-sig")
sents = pd.read_csv("data/processed/cv_sentences.csv", encoding="utf-8-sig")
sample = sample_requirements(req, TARGET_FIELDS, 100, SEED)
sample = assign_requirement_pool(sample, 0.2 if (sents["cv_source"] == "volunteer").any() else 0.0, SEED)
R = encode_cached(cache_only, sample["requirement_text"].tolist(), Path("data/interim/emb_requirements.npz"))
S = encode_cached(cache_only, sents["text"].tolist(), Path("data/interim/emb_sentences.npz"))
r_pos = {r: i for i, r in enumerate(sample["requirement_id"])}
s_pos = {s: i for i, s in enumerate(sents["sentence_id"])}
emb = embedding_pair_matrix(R[data["requirement_id"].map(r_pos).to_numpy()], S[data["sentence_id"].map(s_pos).to_numpy()])
y = data["label"].to_numpy()

# ---- out-of-fold predictions with the app pipeline ----
oof = np.zeros((len(data), 3))
for k, (tr, va) in enumerate(GroupKFold(n_splits=5).split(data, y, groups=data["cv_id"])):
    d_tr, d_va = data.iloc[tr], data.iloc[va]
    word, char = fit_vectorizers(pd.concat([d_tr["requirement_text"], d_tr["text"]]).astype(str).tolist())
    lex_tr = lexical_features(d_tr["requirement_text"], d_tr["text"], word, char)
    sc = StandardScaler().fit(lex_tr)
    X_tr = np.hstack([emb[tr], sc.transform(lex_tr)])
    X_va = np.hstack([emb[va], sc.transform(lexical_features(d_va["requirement_text"], d_va["text"], word, char))])
    Xo, yo = oversample(X_tr, y[tr], SEED)
    mlp = MLPClassifier(hidden_layer_sizes=(HIDDEN,), alpha=ALPHA, learning_rate_init=1e-3, batch_size=64, early_stopping=True,
                        validation_fraction=0.15, n_iter_no_change=8, max_iter=200, random_state=SEED).fit(Xo, yo)
    classes = [str(c) for c in mlp.classes_]
    oof[va] = mlp.predict_proba(X_va)
    print(f"fold {k + 1}: {len(tr)} train / {len(va)} validation pairs")

yi = np.array([classes.index(c) for c in y])
logp = np.log(np.clip(oof, 1e-12, 1))


def scaled(T):
    z = logp / T
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def nll(T):
    return float(-np.log(np.clip(scaled(T)[np.arange(len(yi)), yi], 1e-12, 1)).mean())


def ece(P, bins=10):
    """Expected calibration error: average gap between confidence and accuracy, in 10 confidence bins."""
    conf, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == yi[m]).mean() - conf[m].mean())
    return float(total)


T = float(minimize_scalar(nll, bounds=(0.25, 20.0), method="bounded").x)
P_cal = scaled(T)

# ---- threshold for "possible evidence" ----
ne = classes.index("no_evidence")
called_ne = P_cal.argmax(1) == ne
p_ev = 1 - P_cal[:, ne]
is_ev = yi != ne
rows = []
for t in np.round(np.arange(0.05, 0.51, 0.01), 2):
    flag = called_ne & (p_ev >= t)
    tp = int((flag & is_ev).sum())
    prec = tp / max(1, int(flag.sum()))
    rec = tp / max(1, int((called_ne & is_ev).sum()))
    rows.append({"t": float(t), "flagged": int(flag.sum()), "precision": prec, "recall": rec,
                 "f1": 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)})
grid = pd.DataFrame(rows)
best = grid.loc[grid["f1"].idxmax()]

acc = float((oof.argmax(1) == yi).mean())
report = {
    "temperature": round(T, 4),
    "possible_evidence_threshold": float(best["t"]),
    "fitted_on": "out-of-fold predictions on the 2,395 training pairs (5-fold GroupKFold by CV); test pairs not used",
    "out_of_fold_accuracy": round(acc, 4),
    "mean_confidence_before": round(float(oof.max(1).mean()), 4),
    "mean_confidence_after": round(float(P_cal.max(1).mean()), 4),
    "ece_before": round(ece(oof), 4), "ece_after": round(ece(P_cal), 4),
    "log_loss_before": round(nll(1.0), 4), "log_loss_after": round(nll(T), 4),
    "missed_evidence_pairs": int((called_ne & is_ev).sum()),
    "threshold_precision": round(float(best["precision"]), 4),
    "threshold_recall": round(float(best["recall"]), 4),
}
OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
print(grid.iloc[::5].round(3).to_string(index=False))
