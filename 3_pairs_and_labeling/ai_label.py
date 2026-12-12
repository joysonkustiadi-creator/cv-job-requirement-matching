"""AI initial annotation with Gemini, for AI-assisted human annotation (approved by the lecturer).

Step 1 (this script): Gemini reads each requirement + CV sentence and suggests one of the three labels,
         following the same guidelines the humans use. Every answer, the model name and the prompt are saved.
Step 2 (people):      open your .xlsx sheet. `label` is pre-filled with the AI's suggestion. Read every row,
         change `label` when you disagree, and set `checked` to "yes". Only checked rows count.

Run from the Code folder, in a PowerShell window where the key is set:
    $env:GEMINI_API_KEY = "your-key"          # from https://aistudio.google.com  (never put it in a file)
    python ai_label.py --list-models          # optional: which models your key can use
    python ai_label.py                        # label all pairs, then fill the sheets
Re-running is safe: pairs that already have an AI label are skipped (cache in data/interim/ai_labels/).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the Code folder
sys.path.insert(0, str(ROOT / "src"))            # shared modules live in src/
os.chdir(ROOT)                                   # so data/, labeling/ and results/ resolve

from pairing import LABELS, write_labeling_xlsx

API = "https://generativelanguage.googleapis.com/v1beta"
LABEL_DIR = Path("labeling")
OUT_DIR = Path("data/interim/ai_labels")
CACHE = OUT_DIR / "ai_labels.jsonl"
SHEETS = {"blind_A.xlsx": "blind", "blind_B.xlsx": "blind", "assisted_A.xlsx": "assisted", "assisted_B.xlsx": "assisted"}

GUIDELINES = """You label pairs for a research dataset. Each pair is one JOB REQUIREMENT and one CV SENTENCE.
Question: does this CV sentence show that the person has the skill this requirement asks for?
Judge only the two sentences given. Do not guess what else might be in the CV.

Labels (use exactly these words):
- match: the CV sentence shows the skill using the same term or an obvious variant of it
  (e.g. "Proficient in SQL" / "Wrote SQL queries"; "user-centric" / "user centered").
- different_wording: the CV sentence shows the SAME skill described with different words or a different
  specific tool/term (e.g. "Business Intelligence experience" / "Built Power BI dashboards for the sales team").
- no_evidence: the CV sentence does not show the skill, including when it is only related, broader or more
  general (e.g. "Mastery of Tableau" / "Processed data with Microsoft Excel"; "Kotlin for Android" /
  "knowledge of smartphone operating systems").

Rules:
- Ignore years of experience and seniority.
- A requirement listing several tools: showing at least one listed tool is enough.
- A CV line that is only a skill keyword (e.g. "Tableau") counts as evidence for that skill.
- A shared word with a different meaning is no_evidence (e.g. "Palo Alto firewalls" / "Palo Alto, CA").
- If the requirement is not a skill (company text, benefits, location) or the CV line is broken or only a
  job title, date or heading: no_evidence.
- If unsure, choose the best label and say why in the reason.

Answer ONLY with a JSON list, one object per pair, in the same order:
[{"id": "<pair id>", "label": "match|different_wording|no_evidence", "reason": "<at most 15 words>"}]
"""


SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "id": {"type": "STRING"}, "label": {"type": "STRING", "enum": ["match", "different_wording", "no_evidence"]},
    "reason": {"type": "STRING"}}, "required": ["id", "label"]}}
_use_schema = [True]          # switched off automatically if a model rejects structured output


def _request(key, model, pairs, timeout):
    items = [{"id": r.pair_id, "requirement": r.requirement, "cv_sentence": r.cv_sentence} for r in pairs.itertuples()]
    config = {"temperature": 0, "responseMimeType": "application/json"}
    if _use_schema[0]:
        config["responseSchema"] = SCHEMA        # forces valid JSON in this exact shape
    body = {"contents": [{"role": "user", "parts": [{"text": GUIDELINES + "\nPairs:\n" + json.dumps(items, ensure_ascii=False)}]}],
            "generationConfig": config}
    return requests.post(f"{API}/models/{model}:generateContent", headers={"x-goog-api-key": key},
                         json=body, timeout=timeout)


def call_gemini(key, model, pairs, timeout=300):
    """Returns a list of {id, label, reason}. Bad or broken answers are retried; a batch that keeps
    failing is split into single pairs, and a single pair that keeps failing is skipped (retried next run)."""
    for attempt in range(6):
        try:
            resp = _request(key, model, pairs, timeout)
        except (requests.Timeout, requests.ConnectionError) as e:
            wait = 15 * (attempt + 1)
            print(f"  no answer in time ({type(e).__name__}), retrying in {wait}s ...")
            time.sleep(wait)
            continue
        if resp.status_code in (429, 500, 503):
            wait = 20 * (attempt + 1)
            print(f"  HTTP {resp.status_code}, waiting {wait}s ...")
            time.sleep(wait)
            continue
        if resp.status_code == 400 and _use_schema[0] and "schema" in resp.text.lower():
            print("  model does not accept a response schema; continuing without it")
            _use_schema[0] = False
            continue
        if resp.status_code in (400, 401, 403, 404):
            sys.exit(f"Stopped: HTTP {resp.status_code} - {resp.text[:300]}\n"
                     f"(404 = model name not available for your key: run  python ai_label.py --list-models)")
        resp.raise_for_status()
        try:
            parts = resp.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            answer = json.loads(text)
            if isinstance(answer, list):
                return answer
        except (KeyError, IndexError, ValueError):
            pass
        print("  answer was not valid JSON, asking again ...")
        if attempt >= 1 and len(pairs) > 1:          # split the batch: one pair per request
            out = []
            for i in range(len(pairs)):
                out += call_gemini(key, model, pairs.iloc[i:i + 1], timeout)
            return out
    if len(pairs) == 1:
        print(f"  skipped {pairs.iloc[0].pair_id} for now (no usable answer); it is retried on the next run")
        return []
    sys.exit("Stopped: no usable answer after 6 tries. Run again later, or try --batch 5 or a lighter model "
             "(--model gemini-3.5-flash-lite). Finished pairs are kept.")


def load_cache():
    if not CACHE.exists():
        return {}
    rows = [json.loads(l) for l in CACHE.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["pair_id"]: r for r in rows}


def read_sheet(path):
    return pd.read_excel(path, sheet_name="labels", dtype=str).fillna("")


def fill_sheets(cache):
    """Rewrite each sheet with ai_label / ai_reason, keeping every human edit already made."""
    for name in SHEETS:
        path = LABEL_DIR / name
        if not path.exists():
            continue
        df = read_sheet(path)
        for col in ("ai_label", "ai_reason", "label", "checked", "comment"):
            if col not in df.columns:
                df[col] = ""
        df["ai_label"] = df["pair_id"].map(lambda p: cache.get(p, {}).get("label", ""))
        df["ai_reason"] = df["pair_id"].map(lambda p: cache.get(p, {}).get("reason", ""))
        not_started = df["label"].eq("") & df["checked"].ne("yes")
        df.loc[not_started, "label"] = df.loc[not_started, "ai_label"]     # pre-fill; people correct it
        cols = ["pair_id", "requirement", "cv_sentence", "ai_label", "ai_reason", "label", "checked", "comment"]
        write_labeling_xlsx(df, path, cols=cols)
        print(f"{name}: {df['ai_label'].ne('').sum()}/{len(df)} rows have an AI label, "
              f"{df['checked'].eq('yes').sum()} checked by a person")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--batch", type=int, default=10, help="pairs per request (smaller = faster answers)")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between requests (free-tier rate limits)")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--fill-only", action="store_true", help="only rewrite the sheets from the cache")
    args = ap.parse_args(argv)

    key = os.environ.get("GEMINI_API_KEY")
    if not key and not args.fill_only:
        sys.exit("GEMINI_API_KEY is not set in this window.")
    if args.list_models:
        r = requests.get(f"{API}/models", headers={"x-goog-api-key": key}, params={"pageSize": 200}, timeout=60)
        r.raise_for_status()
        for m in r.json().get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                print(m["name"].replace("models/", ""))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_cache()
    if not args.fill_only:
        pairs = pd.concat([read_sheet(LABEL_DIR / n)[["pair_id", "requirement", "cv_sentence"]]
                           for n in SHEETS if (LABEL_DIR / n).exists()]).drop_duplicates("pair_id")
        todo = pairs[~pairs["pair_id"].isin(cache)].reset_index(drop=True)
        print(f"{len(pairs)} unique pairs, {len(todo)} still need an AI label, model {args.model}")
        info = {"model": args.model, "temperature": 0, "batch_size": args.batch, "prompt": GUIDELINES,
                "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (OUT_DIR / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        with CACHE.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), args.batch):
                chunk = todo.iloc[start:start + args.batch]
                answers = {a.get("id"): a for a in call_gemini(key, args.model, chunk) if isinstance(a, dict)}
                for r in chunk.itertuples():
                    a = answers.get(r.pair_id)
                    if not a or a.get("label") not in LABELS:
                        continue                       # retried on the next run
                    rec = {"pair_id": r.pair_id, "label": a["label"], "reason": str(a.get("reason", ""))[:200],
                           "model": args.model, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cache[r.pair_id] = rec
                f.flush()
                print(f"  {min(start + args.batch, len(todo))}/{len(todo)}  ({time.strftime('%H:%M:%S')})", flush=True)
                time.sleep(args.delay)
        missing = (~pairs["pair_id"].isin(cache)).sum()
        if missing:
            print(f"{missing} pairs got no valid answer: run the script again to retry them.")
    fill_sheets(cache)
    print("Done. Next: each person opens their sheets, reads every row, corrects `label` and sets `checked` = yes.")


if __name__ == "__main__":
    main()
