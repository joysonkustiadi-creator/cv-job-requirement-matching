"""Blind audit of the AI-assisted labels (improvement #1).

    python audit_labels.py make     # build the two audit sheets
    python audit_labels.py score    # after both of you finished labeling
    python audit_labels.py second   # faster route actually used: second AI annotator + human decides disagreements

make : draws a random sample from labeled_pairs.csv (100 different_wording + 25 match + 25 no_evidence,
       fixed seed), HIDES the AI label, mixes the three groups and writes
       labeling/audit/audit_A.xlsx and audit_B.xlsx (same pairs, each labeler works alone).
       The answer key goes to data/interim/audit/audit_key.csv - do not open it while labeling.
score: human-human kappa, how often the humans confirm each AI label, and an estimate of the
       label accuracy of the whole dataset. Writes results/label_audit_*.csv.

Why mixed classes and hidden AI labels: if you only see "different_wording" pairs with the AI answer
next to them, you tend to agree (anchoring). Hidden labels give an honest, independent check.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the Code folder
sys.path.insert(0, str(ROOT / "src"))            # shared modules live in src/
os.chdir(ROOT)                                   # so data/, labeling/ and results/ resolve

from modeling import LABELS
from pairing import write_labeling_xlsx

PAIRS = ROOT / "data" / "processed" / "labeled_pairs.csv"
AUDIT_DIR = ROOT / "labeling" / "audit"
KEY = ROOT / "data" / "interim" / "audit" / "audit_key.csv"
RESULTS = ROOT / "results"
SAMPLE = {"different_wording": 100, "match": 25, "no_evidence": 25}
SEED = 2026
KEEP_THRESHOLD = 0.80        # decided BEFORE looking: below this, the different_wording labels get re-checked


def guide_text():
    try:
        from ai_label import GUIDELINES
        return GUIDELINES.split("Answer ONLY")[0].strip()
    except Exception:
        return "Use the same labeling rules as before (match / different_wording / no_evidence)."


def make():
    if KEY.exists():
        sys.exit(f"{KEY} already exists - the audit sample is fixed, delete it only if you really want a new sample.")
    d = pd.read_csv(PAIRS)
    parts = [d[d["label"] == lab].sample(n, random_state=SEED) for lab, n in SAMPLE.items()]
    s = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["audit_id"] = [f"AU{i+1:03d}" for i in range(len(s))]
    KEY.parent.mkdir(parents=True, exist_ok=True)
    s[["audit_id", "pair_id", "label", "split", "candidate_source", "field"]].rename(
        columns={"label": "ai_label"}).to_csv(KEY, index=False)

    sheet = pd.DataFrame({"audit_id": s["audit_id"], "requirement": s["requirement_text"],
                          "cv_sentence": s["text"], "label": "", "comment": ""})
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment
    for who in ("A", "B"):
        path = AUDIT_DIR / f"audit_{who}.xlsx"
        write_labeling_xlsx(sheet, path, cols=["audit_id", "requirement", "cv_sentence", "label", "comment"])
        wb = load_workbook(path)
        g = wb.create_sheet("guide")
        g.column_dimensions["A"].width = 120
        for line in guide_text().splitlines():
            g.append([line])
        for row in g.iter_rows():
            row[0].alignment = Alignment(wrap_text=True)
        wb.save(path)
    print(f"{len(s)} pairs -> {AUDIT_DIR}/audit_A.xlsx and audit_B.xlsx  (key: {KEY})")
    print(s["label"].value_counts().to_string())


def read(who):
    x = pd.read_excel(AUDIT_DIR / f"audit_{who}.xlsx", sheet_name="labels", dtype=str)
    x["label"] = x["label"].fillna("").str.strip().str.lower()
    bad = x[~x["label"].isin(LABELS)]
    if len(bad):
        sys.exit(f"audit_{who}.xlsx: {len(bad)} rows without a valid label, e.g. {bad['audit_id'].head(5).tolist()}")
    return x[["audit_id", "label"]].rename(columns={"label": f"label_{who}"})


def score():
    key = pd.read_csv(KEY)
    a = key.merge(read("A"), on="audit_id").merge(read("B"), on="audit_id")
    kappa = cohen_kappa_score(a["label_A"], a["label_B"])
    print(f"Human A vs B: agreement {(a.label_A == a.label_B).mean():.3f}, Cohen's kappa {kappa:.3f}")

    # disagreements between A and B need one decision
    adj_path = AUDIT_DIR / "audit_adjudication.xlsx"
    dis = a[a["label_A"] != a["label_B"]]
    a["human"] = a["label_A"].where(a["label_A"] == a["label_B"])
    if len(dis):
        if adj_path.exists():
            adj = pd.read_excel(adj_path, dtype=str)
            adj["final_label"] = adj["final_label"].fillna("").str.strip().str.lower()
            a = a.merge(adj[["audit_id", "final_label"]], on="audit_id", how="left")
            a["human"] = a["human"].fillna(a["final_label"])
        missing = a["human"].isna() | ~a["human"].isin(LABELS)
        if missing.any():
            pairs = pd.read_csv(PAIRS)[["pair_id", "requirement_text", "text"]]
            sheet = dis.merge(pairs, on="pair_id").rename(columns={"requirement_text": "requirement", "text": "cv_sentence"})
            sheet["final_label"] = ""
            sheet["comment"] = ""
            write_labeling_xlsx(sheet, adj_path, cols=["audit_id", "requirement", "cv_sentence", "label_A",
                                                       "label_B", "final_label", "comment"])
            sys.exit(f"{missing.sum()} disagreements: decide them together in {adj_path} (final_label), then run score again.")

    a["confirmed"] = a["human"] == a["ai_label"]
    by_class = a.groupby("ai_label").agg(n=("confirmed", "size"), confirmed=("confirmed", "mean"))
    for who in ("A", "B"):
        by_class[f"confirmed_by_{who}"] = a.groupby("ai_label").apply(lambda g: (g[f"label_{who}"] == g["ai_label"]).mean())
    _lp = pd.read_csv(PAIRS)
    population = _lp["label_round1" if "label_round1" in _lp else "label"].value_counts()   # the original AI labels, as audited
    by_class["pairs_in_dataset"] = population
    est = (by_class["confirmed"] * by_class["pairs_in_dataset"]).sum() / by_class["pairs_in_dataset"].sum()
    confusion = pd.crosstab(a["ai_label"], a["human"], rownames=["AI label"], colnames=["human label"])
    print("\nHow often the humans confirm each AI label:\n", by_class.round(3).to_string())
    print("\nConfusion (rows = AI, columns = humans):\n", confusion.to_string())
    print(f"\nEstimated accuracy of all {population.sum()} AI labels (weighted by class size): {est:.3f}")
    dw = by_class.loc["different_wording", "confirmed"]
    print(f"different_wording confirmed: {dw:.3f} (threshold set in advance: {KEEP_THRESHOLD})")
    print("-> keep the labels and report the noise estimate" if dw >= KEEP_THRESHOLD
          else "-> below threshold: re-check the different_wording labels before retraining")
    RESULTS.mkdir(exist_ok=True)
    by_class.assign(kappa_A_B=kappa, estimated_overall_accuracy=est).to_csv(RESULTS / "label_audit_summary.csv")
    confusion.to_csv(RESULTS / "label_audit_confusion.csv")
    a.to_csv(RESULTS / "label_audit_pairs.csv", index=False)


SECOND = ROOT / "data" / "interim" / "audit" / "second_annotator_labels.csv"   # Claude, labeled without seeing Gemini
ADJ2 = AUDIT_DIR / "audit_disagreements.xlsx"


def second():
    """Route used in the project: a second AI annotator (Claude) labeled the 150 audit pairs blind to Gemini.
    Where both AIs agree, the label is accepted. Where they disagree, the humans pick one of the two answers
    in audit_disagreements.xlsx (shown as option 1 / option 2 in random order, so you don't know which AI said what)."""
    key = pd.read_csv(KEY).merge(pd.read_csv(SECOND), on="audit_id")
    print(f"Gemini vs second annotator: agreement {(key.ai_label == key.second).mean():.3f}, "
          f"kappa {cohen_kappa_score(key.ai_label, key.second):.3f}")
    dis = key[key.ai_label != key.second].copy()
    if not ADJ2.exists():
        pairs = pd.read_csv(PAIRS)[["pair_id", "requirement_text", "text"]]
        dis = dis.merge(pairs, on="pair_id")
        flip = pd.Series(range(len(dis))).sample(frac=1, random_state=SEED).to_numpy() % 2 == 0
        dis["option_1"] = dis["ai_label"].where(flip, dis["second"])
        dis["option_2"] = dis["second"].where(flip, dis["ai_label"])
        sheet = dis.rename(columns={"requirement_text": "requirement", "text": "cv_sentence"}).sort_values("audit_id")
        sheet["final_label"] = ""; sheet["comment"] = ""
        write_labeling_xlsx(sheet, ADJ2, cols=["audit_id", "requirement", "cv_sentence", "option_1", "option_2", "final_label", "comment"])
        sys.exit(f"{len(dis)} disagreements -> {ADJ2}: pick final_label (usually option 1 or option 2), then run again.")
    adj = pd.read_excel(ADJ2, dtype=str)[["audit_id", "final_label"]]
    adj["final_label"] = adj["final_label"].fillna("").str.strip().str.lower()
    if (~adj["final_label"].isin(LABELS)).any():
        sys.exit(f"{(~adj['final_label'].isin(LABELS)).sum()} rows in {ADJ2.name} still without a valid final_label")
    key = key.merge(adj, on="audit_id", how="left")
    key["human"] = key["final_label"].fillna(key["ai_label"])          # agreed pairs: both AIs' label
    key["label_A"] = key["label_B"] = key["human"]
    a = key
    a["confirmed"] = a["human"] == a["ai_label"]
    by_class = a.groupby("ai_label").agg(n=("confirmed", "size"), confirmed=("confirmed", "mean"))
    _lp = pd.read_csv(PAIRS)
    population = _lp["label_round1" if "label_round1" in _lp else "label"].value_counts()   # the original AI labels, as audited
    by_class["pairs_in_dataset"] = population
    est = (by_class["confirmed"] * by_class["pairs_in_dataset"]).sum() / by_class["pairs_in_dataset"].sum()
    confusion = pd.crosstab(a["ai_label"], a["human"], rownames=["Gemini label"], colnames=["final audit label"])
    won = (a.loc[a.final_label.notna(), "final_label"] == a.loc[a.final_label.notna(), "ai_label"]).mean()
    print(f"In the disagreements, the humans sided with Gemini {won:.0%} of the time")
    print("\nHow often the final audit label confirms each Gemini label:\n", by_class.round(3).to_string())
    print("\n", confusion.to_string())
    print(f"\nEstimated accuracy of all {population.sum()} Gemini labels (weighted by class size): {est:.3f}")
    dw = by_class.loc["different_wording", "confirmed"]
    print(f"different_wording confirmed: {dw:.3f} (threshold set in advance: {KEEP_THRESHOLD})")
    print("-> keep the labels and report the noise estimate" if dw >= KEEP_THRESHOLD
          else "-> below threshold: re-check the different_wording labels before retraining")
    RESULTS.mkdir(exist_ok=True)
    by_class.assign(estimated_overall_accuracy=est, humans_sided_with_gemini=won).to_csv(RESULTS / "label_audit_summary.csv")
    confusion.to_csv(RESULTS / "label_audit_confusion.csv")
    a.to_csv(RESULTS / "label_audit_pairs.csv", index=False)


if __name__ == "__main__":
    {"make": make, "score": score, "second": second}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
