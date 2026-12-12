"""
Job source loaders. Every loader returns the SAME columns, so the cleaning notebook does
not care where a job came from:

    job_id          str   unique across sources (prefixed with the source name)
    source          str   "kalibrr", "headcount", or the name you give a CSV
    title           str
    function        str   Kalibrr's job function; None for other sources (see it_context)
    raw_lines       list  candidate requirement lines (before cleaning)
    lines_from      str   "qualifications" (Kalibrr field) or "description_section"
    found_heading   bool  for descriptions: was a requirements heading found?
    is_entry_level  bool
    url             str
"""

import json
import re
from pathlib import Path

import pandas as pd

from text_utils import extract_requirement_lines, text_to_lines

COLUMNS = ["job_id", "source", "title", "function", "raw_lines", "lines_from",
           "found_heading", "is_entry_level", "url"]

ENTRY_TITLE = r"\b(intern|internship|junior|jr\.?|entry[- ]level|graduate|new grad|trainee|magang|fresh ?grad\w*|associate)\b"


def entry_level_from_title(title: str) -> bool:
    return re.search(ENTRY_TITLE, (title or "").lower()) is not None


def _from_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Shared step for sources that only have a full description text."""
    pairs = df["description"].apply(lambda d: extract_requirement_lines(text_to_lines(d)))
    df["raw_lines"] = pairs.str[0]
    df["found_heading"] = pairs.str[1]
    df["lines_from"] = "description_section"
    df["function"] = None
    df["is_entry_level"] = df["title"].apply(entry_level_from_title)
    return df


def load_kalibrr(jsonl_path: Path, csv_path: Path) -> pd.DataFrame:
    """Kalibrr gives qualifications as a separate list, so no section extraction is needed."""
    if Path(jsonl_path).exists():
        recs = [json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        df = pd.DataFrame(recs)
        df["raw_lines"] = df["qualification_lines"]
    elif Path(csv_path).exists():
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        df["raw_lines"] = df["qualifications_text"].fillna("").str.split("\n")
    else:
        return pd.DataFrame(columns=COLUMNS)
    df["raw_lines"] = df["raw_lines"].apply(lambda xs: [x for x in xs if isinstance(x, str) and x.strip()])
    df["job_id"] = "kalibrr_" + df["job_id"].astype(str)
    df["source"] = "kalibrr"
    df["lines_from"] = "qualifications"
    df["found_heading"] = True
    codes = pd.to_numeric(df["work_experience_code"], errors="coerce")
    fresh = df["is_open_to_fresh_grads"].fillna(False).astype(str).str.lower().isin(["true", "1"])
    df["is_entry_level"] = codes.isin([100, 200]) | fresh
    return df[COLUMNS]


def load_headcount(jsonl_path: Path) -> pd.DataFrame:
    """Jobs saved by fetch_headcount.py."""
    if not Path(jsonl_path).exists():
        return pd.DataFrame(columns=COLUMNS)
    recs = [json.loads(l) for l in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(recs)
    # The same posting is often listed several times (one job_id per city). Keep one copy,
    # otherwise one employer's text counts as several jobs.
    before = len(df)
    df = df.drop_duplicates(subset=["description"], keep="first")
    if before > len(df):
        print(f"load_headcount: dropped {before - len(df)} duplicate postings (same description)")
    df["job_id"] = "headcount_" + df["job_id"].astype(str)
    df["source"] = "headcount"
    return _from_descriptions(df)[COLUMNS]


def load_generic_csv(path: Path, source: str, id_col: str, title_col: str, text_col: str,
                     url_col: str = None) -> pd.DataFrame:
    """Any public CSV of postings with a full description column (e.g. a Kaggle dataset)."""
    df = pd.read_csv(path)
    missing = [c for c in (id_col, title_col, text_col) if c not in df.columns]
    if missing:
        raise KeyError(f"{path}: columns {missing} not found. Available: {df.columns.tolist()}")
    df = df.rename(columns={id_col: "job_id", title_col: "title", text_col: "description"})
    df["job_id"] = f"{source}_" + df["job_id"].astype(str)
    df["source"] = source
    df["url"] = df[url_col] if url_col else None
    return _from_descriptions(df)[COLUMNS]