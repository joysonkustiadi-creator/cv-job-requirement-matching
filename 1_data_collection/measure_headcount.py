"""Measure how usable Headcount descriptions are BEFORE a bulk pull.

Fetches a small sample (default 2 queries x 50 jobs = ~100 records of the
100,000 free per month) and reports, per query:
  - how many jobs have an empty description, and the description.state values
  - description length (median)
  - how many have a requirement heading our extractor finds (headings on their own line)
  - how many mention a requirement keyword anywhere (also inline, e.g. "... Requirements: • ...")

Run in the PowerShell window where HEADCOUNTLABS_API_KEY is set:
    python measure_headcount.py
    python measure_headcount.py --queries "software engineer" "ui ux designer" --n 50
Raw responses are saved to data/raw/headcount/measure/ so nothing is fetched twice.
"""
import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import requests

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the Code folder
sys.path.insert(0, str(ROOT / "src"))            # shared modules live in src/
os.chdir(ROOT)                                   # so data/, labeling/ and results/ resolve

from text_utils import text_to_lines, extract_requirement_lines

URL = "https://api.headcountlabs.com/v1/jobs"
INLINE_REQ = re.compile(
    r"\b(requirements?|qualifications?|what you(?:'|’)?ll need|what we(?:'|’)?re looking for|"
    r"who you are|about you|must[- ]haves?|skills (?:and|&) experience|kualifikasi|persyaratan)\s*[:：]",
    re.IGNORECASE,
)


def unwrap(x):
    return x.get("value") if isinstance(x, dict) else x


def state_of(x):
    return x.get("state") if isinstance(x, dict) else ("plain" if x else "missing")


def fetch(session, query, n, page_size, cache_dir):
    jobs, cursor, page = [], None, 0
    while len(jobs) < n:
        cache = cache_dir / f"{re.sub(r'[^a-z0-9]+', '_', query.lower())}_p{page}.json"
        if cache.exists():
            payload = json.loads(cache.read_text(encoding="utf-8"))
        else:
            params = {"q": query, "limit": page_size}
            if cursor:
                params["cursor"] = cursor
            resp = session.get(URL, params=params, timeout=30)
            if resp.status_code == 400 and cursor:
                # Retry once with the cursor alone, in case the API wants no other params with it.
                print(f"  page {page}: HTTP 400 with q+limit+cursor -> {resp.text[:300]}")
                resp = session.get(URL, params={"cursor": cursor}, timeout=30)
                print(f"  page {page}: retry with cursor only -> HTTP {resp.status_code}")
            if resp.status_code in (401, 402, 403, 429):
                sys.exit(f"Stopped: HTTP {resp.status_code} - {resp.text[:200]}")
            if not resp.ok:
                print(f"  page {page}: HTTP {resp.status_code} -> {resp.text[:300]}")
                print(f"  keeping the {len(jobs)} jobs fetched so far for this query")
                break
            payload = resp.json()
            cache.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            time.sleep(1.0)
        jobs.extend(payload.get("data", []))
        cursor = payload.get("next_cursor")
        page += 1
        if not cursor or not payload.get("data"):
            break
    return jobs[:n]


def report(query, jobs):
    descs = [unwrap(j.get("description")) or "" for j in jobs]
    states = Counter(state_of(j.get("description")) for j in jobs)
    non_empty = [d for d in descs if d.strip()]
    found_flags = [extract_requirement_lines(text_to_lines(d))[1] for d in non_empty]
    found = sum(found_flags)
    inline = sum(f or bool(INLINE_REQ.search(d)) for f, d in zip(found_flags, non_empty))
    stale = sum(bool(j.get("stale")) for j in jobs)
    print("=" * 70)
    print(f"query: {query!r}   jobs: {len(jobs)}   stale: {stale}")
    print(f"description.state     : {dict(states)}")
    print(f"non-empty description : {len(non_empty)} / {len(jobs)}")
    if non_empty:
        print(f"median length (chars) : {int(statistics.median(len(d) for d in non_empty))}")
    print(f"heading found (lines) : {found} / {len(non_empty)}   <- what notebook 02 can use today")
    print(f"req keyword anywhere  : {inline} / {len(non_empty)}   <- upper bound if we parse inline headings")
    by_source = Counter()
    for j in jobs:
        postings = j.get("postings") or [{}]
        by_source[(postings[0].get("source", "?"), state_of(j.get("description")))] += 1
    print("source x description.state:")
    for (src, st), c in by_source.most_common():
        print(f"   {src:<22} {st:<20} {c}")
    return {"jobs": len(jobs), "non_empty": len(non_empty), "found": found, "inline": inline}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="*", default=["data analyst", "software engineer"])
    ap.add_argument("--n", type=int, default=50, help="jobs per query")
    ap.add_argument("--page-size", type=int, default=25)
    ap.add_argument("--out-dir", default="data/raw/headcount/measure")
    args = ap.parse_args(argv)

    key = os.environ.get("HEADCOUNTLABS_API_KEY")
    if not key:
        sys.exit("HEADCOUNTLABS_API_KEY is not set in this window.")
    cache_dir = Path(args.out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}", "Accept": "application/json"})

    totals = Counter()
    for q in args.queries:
        totals.update(report(q, fetch(session, q, args.n, args.page_size, cache_dir)))
    print("=" * 70)
    print(f"TOTAL  jobs {totals['jobs']} | with description {totals['non_empty']} | "
          f"heading found {totals['found']} | keyword anywhere {totals['inline']}")


if __name__ == "__main__":
    main()