"""
Pull job postings WITH description text from the Headcount Labs live API.

Why the API and not the public dataset: the Hugging Face dataset and the GitHub job lists
contain titles, employers, locations and pay, but no description text (their README says
so). Only the live API returns descriptions. This is an official API with a key, not scraping.

Setup
1. Create a free key at https://api.headcountlabs.com/data/signup
2. Put it in an environment variable (never in code or in the notebook):
       PowerShell:  $env:HEADCOUNTLABS_API_KEY = "your-key"
3. First run a PROBE. It fetches 3 jobs and saves the raw JSON so we can see the real
   field names before spending credits:
       python fetch_headcount.py --probe
   Send the printed key list (or data/raw/headcount/probe.json) to your teammate / reviewer.
4. Then the real pull, e.g. 60 jobs per query:
       python fetch_headcount.py --per-query 60
   Extra API filters are passed through unchanged, e.g. --extra country=ID
   (check the API docs for the exact filter names; this script does not guess them).

Credits: every job the API returns costs one record of the free 100,000 per month, even one
you fetched before. Each finished query is cached under data/raw/headcount/<date>/, so
re-running on the same day reads the cache and costs nothing.

Pagination: cursors are tied to a catalog snapshot that refreshes every 1-3 minutes, so a
query's pages are fetched back to back and restarted once if the snapshot changes.

Output
- data/raw/headcount/<date>/*.json   raw API responses (never edited)
- data/raw/headcount_jobs.jsonl      one normalised job per line: job_id, title, description,
                                     url, search_queries, fetched_at  (merged across runs)
"""

import argparse
from collections import Counter
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the Code folder
sys.path.insert(0, str(ROOT / "src"))            # shared modules live in src/
os.chdir(ROOT)                                   # so data/, labeling/ and results/ resolve


API_BASE = "https://api.headcountlabs.com"
JOBS_PATH = "/v1/jobs"

# Same idea as the Kalibrr search plan: several keywords per field.
QUERIES = {
    "Data and AI": ["data analyst", "data scientist", "data engineer", "machine learning engineer",
                    "business intelligence analyst", "analytics engineer"],
    "Software": ["software engineer", "backend developer", "frontend developer", "full stack developer",
                 "mobile developer", "qa engineer", "devops engineer"],
    "Cybersecurity": ["security analyst", "security engineer", "cybersecurity", "soc analyst", "penetration tester"],
    "Product and Business Analysis": ["business analyst", "product manager", "product owner", "product analyst"],
    "UI/UX Design": ["ux designer", "ui designer", "product designer", "ux researcher"],
}

LIST_KEYS = ["jobs", "data", "results", "items", "records"]
ID_KEYS = ["job_id", "id", "uuid"]
TITLE_KEYS = ["title", "job_title", "name"]
DESC_KEYS = ["description", "description_text", "description_html", "job_description", "body", "content", "text"]
URL_KEYS = ["posting_url", "url", "apply_url", "application_url", "job_url"]
CURSOR_KEYS = ["next_cursor", "cursor", "next_page_token", "nextCursor"]


class StopFetch(RuntimeError):
    """Auth error, refusal or quota problem: stop instead of retrying."""


class StaleCursor(RuntimeError):
    """The catalog snapshot changed between two pages (seen every 1-3 minutes), so the cursor died."""


# ---------------------------------------------------------------------------
# Parsing helpers (kept defensive because we have not seen a real response yet)
# ---------------------------------------------------------------------------
def unwrap(value):
    """Headcount stores some fields as {"state": "known", "value": ...}; return the plain value."""
    if isinstance(value, dict) and "value" in value and ("state" in value or len(value) <= 2):
        return value["value"]
    return value


def first_value(record: dict, keys):
    for k in keys:
        if k in record:
            v = unwrap(record[k])
            if isinstance(v, dict):                       # e.g. {"html": ..., "text": ...}
                v = v.get("text") or v.get("html") or v.get("value")
            if v not in (None, "", [], {}):
                return v
    return None


def find_description(record: dict):
    """Look at the top level first, then one level down (e.g. inside 'postings' or 'source')."""
    v = first_value(record, DESC_KEYS)
    if v:
        return v
    for child in record.values():
        child = unwrap(child)
        if isinstance(child, list) and child and isinstance(child[0], dict):
            child = child[0]
        if isinstance(child, dict):
            v = first_value(child, DESC_KEYS)
            if v:
                return v
    return None


def find_job_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in LIST_KEYS:
            if isinstance(payload.get(k), list):
                return payload[k]
        for v in payload.values():                 # any list of dicts
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    return []


def find_next(payload):
    """Return ('cursor', value) or ('url', next_url) or (None, None)."""
    if not isinstance(payload, dict):
        return None, None
    places = [payload] + [payload[k] for k in ("meta", "metadata", "pagination", "page_info") if isinstance(payload.get(k), dict)]
    for p in places:
        for k in CURSOR_KEYS:
            if p.get(k):
                return "cursor", p[k]
        if isinstance(p.get("next"), str) and p["next"].startswith("http"):
            return "url", p["next"]
    return None, None


def normalise(record: dict, query: str):
    desc = find_description(record)
    postings = record.get("postings") if isinstance(record.get("postings"), list) else []
    first_posting = postings[0] if postings and isinstance(postings[0], dict) else {}
    desc_field = record.get("description")
    return {
        "job_id": str(first_value(record, ID_KEYS)),
        "title": first_value(record, TITLE_KEYS) or "",
        "description": desc if isinstance(desc, str) else (json.dumps(desc) if desc else ""),
        # Seen in the probe: description = {"state": "known" | "source_omitted" | "extraction_failed", "value": ...}
        "description_state": desc_field.get("state") if isinstance(desc_field, dict) else None,
        "url": first_value(record, URL_KEYS) or first_value(first_posting, URL_KEYS),
        "source_site": first_posting.get("source"),          # the job board the posting came from
        "stale": bool(record.get("stale")),
        "search_queries": [query],
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def key_tree(obj, prefix="", depth=0, out=None):
    """List of 'path: type' strings, to show the response structure in the probe."""
    out = [] if out is None else out
    if depth > 3:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(f"{prefix}{k}: {type(unwrap(v)).__name__}")
            key_tree(v, prefix + k + ".", depth + 1, out)
    elif isinstance(obj, list) and obj:
        key_tree(obj[0], prefix + "[0].", depth + 1, out)
    return out


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Client:
    def __init__(self, api_key: str, delay: float):
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}", "Accept": "application/json"})
        self.delay = delay
        self.requests_made = 0

    def get(self, url: str, params=None) -> dict:
        for attempt in (1, 2, 3):
            time.sleep(self.delay)
            self.requests_made += 1
            resp = self.session.get(url, params=params, timeout=30)
            if resp.status_code in (401, 403):
                raise StopFetch(f"{resp.status_code}: check your API key / plan. Body: {resp.text[:300]}")
            if resp.status_code == 402:
                raise StopFetch("402: monthly credits used up.")
            if resp.status_code == 429:
                print(f"  429 rate limited, waiting {30 * attempt}s ...")
                time.sleep(30 * attempt)
                continue
            if resp.status_code == 400 and "cursor" in resp.text.lower():
                raise StaleCursor(resp.text[:200])
            resp.raise_for_status()
            return resp.json()
        raise StopFetch("still rate limited after 3 tries")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def fetch_query(client: Client, url: str, params: dict, max_pages: int, cache_dir: Path, name: str) -> list:
    """All pages of one query, fetched back to back.

    Headcount cursors belong to one catalog snapshot, and the snapshot refreshes every 1-3
    minutes. So we never mix a cached page with a live one: a query is either read
    completely from cache (marked done) or fetched completely live. If the snapshot changes
    in the middle, we restart the query once from page 0.
    """
    done = cache_dir / f"{name}__done"
    if done.exists():
        pages, p = [], 0
        while (cache_dir / f"{name}__p{p}.json").exists():
            pages.append(json.loads((cache_dir / f"{name}__p{p}.json").read_text(encoding="utf-8")))
            p += 1
        return pages
    for attempt in (1, 2):
        pages, page_params = [], dict(params)
        try:
            for p in range(max_pages):
                payload = client.get(url, page_params)
                pages.append(payload)
                kind, value = find_next(payload)
                if not find_job_list(payload) or kind != "cursor":
                    break
                page_params = {**params, "cursor": value}
            break
        except StaleCursor:
            print(f"  snapshot changed during '{params.get('q')}' (attempt {attempt}); "
                  + ("restarting from page 0" if attempt == 1 else f"keeping {len(pages)} page(s)"))
    for p, payload in enumerate(pages):
        (cache_dir / f"{name}__p{p}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    done.write_text("ok", encoding="utf-8")
    return pages


def load_existing(path: Path) -> dict:
    jobs = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                jobs[r["job_id"]] = r
    return jobs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true", help="fetch 3 jobs, save raw JSON, print the field names, stop")
    ap.add_argument("--fields", nargs="*", default=list(QUERIES))
    ap.add_argument("--per-query", type=int, default=50, help="max jobs to keep per query")
    ap.add_argument("--page-size", type=int, default=25)
    ap.add_argument("--max-pages", type=int, default=4)
    ap.add_argument("--extra", nargs="*", default=[], help="extra API filters as key=value, passed unchanged")
    ap.add_argument("--delay", type=float, default=0.3, help="seconds between requests (kept short: cursors expire with the snapshot)")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args(argv)

    api_key = os.environ.get("HEADCOUNTLABS_API_KEY")
    if not api_key:
        print("Set the HEADCOUNTLABS_API_KEY environment variable first (see the top of this file).")
        return 1
    extra = dict(kv.split("=", 1) for kv in args.extra)

    out = Path(args.out_dir)
    cache = out / "raw" / "headcount" / datetime.now().strftime("%Y-%m-%d")
    cache.mkdir(parents=True, exist_ok=True)
    client = Client(api_key, args.delay)
    url = API_BASE + JOBS_PATH

    if args.probe:
        payload = client.get(url, {"q": "data analyst", "limit": 3, **extra})
        probe_path = out / "raw" / "headcount" / "probe.json"
        probe_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Response structure:")
        for line in key_tree(payload):
            print("  ", line)
        jobs = find_job_list(payload)
        print(f"\n{len(jobs)} jobs in the response.")
        if jobs:
            n = normalise(jobs[0], "data analyst")
            print("Detected -> job_id:", n["job_id"], "| title:", n["title"],
                  "| description chars:", len(n["description"]), "| url:", n["url"])
            if not n["description"]:
                print("WARNING: no description field found. Add its key to DESC_KEYS in this file.")
        print(f"Saved {probe_path}. Requests made: {client.requests_made}")
        return 0

    jsonl = out / "raw" / "headcount_jobs.jsonl"
    jobs = load_existing(jsonl)
    before = len(jobs)
    skipped = Counter()
    try:
        for field in args.fields:
            for q in QUERIES[field]:
                params = {"q": q, "limit": args.page_size, **extra}
                name = f"{slug(q)}__{slug(json.dumps(extra, sort_keys=True))}__{args.page_size}x{args.max_pages}"
                kept_for_query = 0
                for payload in fetch_query(client, url, params, args.max_pages, cache, name):
                    for rec in find_job_list(payload):
                        n = normalise(rec, q)
                        if n["stale"]:
                            skipped["stale"] += 1
                            continue
                        if not n["description"]:
                            skipped[f"no description ({n['description_state']})"] += 1
                            continue
                        if n["job_id"] in jobs:
                            if q not in jobs[n["job_id"]]["search_queries"]:
                                jobs[n["job_id"]]["search_queries"].append(q)
                            continue
                        if kept_for_query >= args.per_query:
                            continue
                        n["search_field"] = field
                        jobs[n["job_id"]] = n
                        kept_for_query += 1
                print(f"[{field}] '{q}': +{kept_for_query} jobs (total {len(jobs)})")
    except StopFetch as e:
        print(f"\nSTOPPED: {e}")
    finally:
        jsonl.parent.mkdir(parents=True, exist_ok=True)
        with jsonl.open("w", encoding="utf-8") as f:
            for r in jobs.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nSaved {len(jobs)} jobs (+{len(jobs) - before} new) to {jsonl}. "
              f"API requests this run: {client.requests_made}.")
        for reason, c in skipped.most_common():
            print(f"  skipped {c:>5}  {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())