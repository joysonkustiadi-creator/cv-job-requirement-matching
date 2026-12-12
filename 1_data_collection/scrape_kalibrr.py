"""
Kalibrr job posting scraper (v2, field-targeted) for the CV-Job Matching project.

What changed from v1 and why:
v1 collected whatever a keyword search returned. Kalibrr's search is fuzzy, so more
than half of the jobs were outside our fields (teachers, accountants, leasing sales).
v2 filters at three levels:

1. Server-side filter: Kalibrr's own `function` filter (IT and Software, plus Media and
   Creatives for UI/UX), and optionally an experience filter (--experience 100 200).
2. Client-side relevance check: each job title is classified with job_fields.py (the same
   rules the cleaning notebook uses). Only jobs whose field is in TARGET_FIELDS are kept.
3. Stopping thresholds per keyword:
   - stop when the keyword's field already has --target-per-field jobs,
   - stop after --max-pages pages,
   - stop when the share of relevant jobs in the last two pages falls below
     --min-relevance (results are sorted by relevance, so later pages drift off-topic).

Experience codes (confirmed from Kalibrr's own filter links):
  100 = Internship / OJT, 200 = Entry level / Junior, 300 = Associate / Supervisor,
  400 = Mid-senior / Manager.

Politeness: robots.txt is checked (Kalibrr only disallows /root and /candidate/profile),
requests are spaced by a random delay, every response is cached, and a 403 stops the run.

Output:
- data/raw/kalibrr/search_v2/*.json   cached API responses (raw, never edited)
- data/raw/kalibrr_jobs.jsonl         kept jobs, one JSON per line
- data/interim/kalibrr_jobs.csv       kept jobs as a flat table
- data/interim/kalibrr_rejected.csv   rejected jobs and the reason (for transparency)

Usage:
    python scrape_kalibrr.py                              # all experience levels
    python scrape_kalibrr.py --experience 100 200         # internship + entry level only
    python scrape_kalibrr.py --fields "Data and AI" --target-per-field 150
"""

import argparse
import csv
import html
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode, urlparse

import requests
from bs4 import BeautifulSoup

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # the Code folder
sys.path.insert(0, str(ROOT / "src"))            # shared modules live in src/
os.chdir(ROOT)                                   # so data/, labeling/ and results/ resolve

from job_fields import TARGET_FIELDS, assign_field

BASE = "https://www.kalibrr.com"
ROBOTS_URL = f"{BASE}/robots.txt"
SEARCH_PATH = "/kjs/job_board/search"
PAGE_SIZE = 15
USER_AGENT = "BINUS-TextMining-StudentProject/1.0 (academic research; polite crawler)"

IT = "IT and Software"
MEDIA = "Media and Creatives"

# field -> (Kalibrr functions to filter on, search keywords)
SEARCH_PLAN = {
    "Data and AI": ([IT], ["data analyst", "data scientist", "data engineer", "machine learning",
                           "artificial intelligence", "business intelligence", "analytics", "big data"]),
    "Software": ([IT], ["software engineer", "backend developer", "frontend developer", "fullstack developer",
                        "mobile developer", "web developer", "quality assurance", "devops"]),
    "Cybersecurity": ([IT], ["cyber security", "security engineer", "security analyst",
                             "information security", "penetration tester", "soc analyst"]),
    "Product and Business Analysis": ([IT], ["business analyst", "product manager", "product owner",
                                             "product analyst"]),
    "UI/UX Design": ([IT, MEDIA], ["ui ux designer", "ux designer", "ui designer", "product designer",
                                   "ux researcher"]),
}


# ---------------------------------------------------------------------------
# robots.txt (wildcard-aware)
# ---------------------------------------------------------------------------
class RobotsRules:
    def __init__(self, robots_text: str):
        self.disallow, self.allow, applies = [], [], False
        for raw in robots_text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = [p.strip() for p in line.split(":", 1)]
            key = key.lower()
            if key == "user-agent":
                applies = value == "*"
            elif applies and key == "disallow" and value:
                self.disallow.append(self._to_regex(value))
            elif applies and key == "allow" and value:
                self.allow.append(self._to_regex(value))

    @staticmethod
    def _to_regex(pattern: str):
        end = pattern.endswith("$")
        pattern = pattern[:-1] if end else pattern
        return re.compile("^" + re.escape(pattern).replace(r"\*", ".*") + ("$" if end else ""))

    def is_allowed(self, url: str) -> bool:
        p = urlparse(url)
        path = p.path + (f"?{p.query}" if p.query else "")
        if any(r.match(path) for r in self.allow):
            return True
        return not any(r.match(path) for r in self.disallow)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class BlockedError(RuntimeError):
    """The site answered 403. We stop: retrying a refusal only prolongs a block."""


class PoliteSession:
    def __init__(self, delay: float):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
        self._last = 0.0
        self.requests_made = 0

    def get(self, url: str) -> requests.Response:
        for attempt in (1, 2, 3):
            wait = self.delay + random.uniform(0, self.delay / 2) - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.requests_made += 1
            resp = self.session.get(url, timeout=30)
            if resp.status_code == 403:
                raise BlockedError(f"403 Forbidden for {url}")
            if resp.status_code in (429, 503):
                print(f"  [{resp.status_code}] slowing down, waiting {60 * attempt}s ...")
                time.sleep(60 * attempt)
                continue
            resp.raise_for_status()
            return resp
        raise BlockedError(f"still rate-limited after retries: {url}")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def search_url(keyword: str, function: str, offset: int, experience: list) -> str:
    params = [("limit", PAGE_SIZE), ("offset", offset), ("text", keyword), ("function", function)]
    params += [("work_experience", e) for e in experience]
    return f"{BASE}{SEARCH_PATH}?{urlencode(params)}"


def cache_name(keyword: str, function: str, offset: int, experience: list) -> str:
    exp = "all" if not experience else "-".join(map(str, experience))
    return f"{slugify(keyword)}__{slugify(function)}__exp-{exp}__offset{offset}.json"


def fetch_json_cached(http: PoliteSession, url: str, cache_path: Path) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    data = http.get(url).json()
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def html_to_lines(fragment: str) -> list:
    """One <li>/<p> becomes one text line; bullets are where single requirements live."""
    if not fragment:
        return []
    soup = BeautifulSoup(fragment, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    blocks = soup.find_all(["li", "p", "h1", "h2", "h3", "h4", "div"])
    leaves = [b for b in blocks if not b.find(["li", "p", "div"])] or [soup]
    lines = []
    for b in leaves:
        for part in b.get_text(" ").split("\n"):
            text = re.sub(r"\s+", " ", html.unescape(part)).strip(" \t-•·*")
            if text:
                lines.append(text)
    return lines


def extract_job(job: dict, job_field: str, keyword: str) -> dict:
    company_code = (job.get("company") or {}).get("code") or ""
    # Company name and contact details are intentionally not stored (privacy rule).
    return {
        "job_id": job.get("id"),
        "url": f"{BASE}/id-ID/c/{company_code}/jobs/{job.get('id')}/{job.get('slug', '')}",
        "title": (job.get("name") or "").strip(),
        "function": job.get("function"),
        "job_field": job_field,
        "tenure": job.get("tenure"),
        "work_experience_code": job.get("work_experience"),
        "education_level_code": job.get("education_level"),
        "is_open_to_fresh_grads": job.get("is_open_to_fresh_grads"),
        "qualification_lines": html_to_lines(job.get("qualifications") or ""),
        "description_lines": html_to_lines(job.get("description") or ""),
        "activation_date": job.get("activation_date"),
        "search_keywords": [keyword],
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
CSV_FIELDS = ["job_id", "url", "title", "function", "job_field", "tenure", "work_experience_code",
              "education_level_code", "is_open_to_fresh_grads", "search_keywords",
              "qualifications_text", "description_text", "activation_date", "scraped_at"]


def write_outputs(kept: dict, rejected: dict, out_dir: Path):
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "interim").mkdir(parents=True, exist_ok=True)
    records = list(kept.values())
    with (out_dir / "raw" / "kalibrr_jobs.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "interim" / "kalibrr_jobs.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in records:
            row = {k: r.get(k) for k in CSV_FIELDS}
            row["search_keywords"] = "; ".join(r["search_keywords"])
            row["qualifications_text"] = "\n".join(r["qualification_lines"])
            row["description_text"] = "\n".join(r["description_lines"])
            w.writerow(row)
    with (out_dir / "interim" / "kalibrr_rejected.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["job_id", "title", "function", "assigned_field", "reason", "keyword"])
        w.writeheader()
        w.writerows(rejected.values())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fields", nargs="*", default=list(SEARCH_PLAN), help="fields to scrape")
    ap.add_argument("--target-per-field", type=int, default=120, help="stop a field once it has this many jobs")
    ap.add_argument("--max-pages", type=int, default=8, help="max pages (x15 jobs) per keyword and function")
    ap.add_argument("--min-relevance", type=float, default=0.2,
                    help="stop a keyword when fewer than this share of the last two pages is relevant")
    ap.add_argument("--experience", nargs="*", type=int, default=[],
                    help="Kalibrr experience codes to keep, e.g. 100 200 (default: all)")
    ap.add_argument("--delay", type=float, default=4.0, help="base seconds between requests")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "raw" / "kalibrr" / "search_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    http = PoliteSession(args.delay)

    kept, rejected = {}, {}          # job_id -> record
    per_field = {f: 0 for f in TARGET_FIELDS}

    try:
        robots_path = out_dir / "raw" / "kalibrr" / "robots_snapshot.txt"
        if not robots_path.exists():
            robots_path.write_text(http.get(ROBOTS_URL).text, encoding="utf-8")
        robots = RobotsRules(robots_path.read_text(encoding="utf-8"))

        for field in args.fields:
            functions, keywords = SEARCH_PLAN[field]
            for keyword in keywords:
                for function in functions:
                    if per_field[field] >= args.target_per_field:
                        break
                    recent = []  # relevance flags of the last two pages
                    total = None
                    for page in range(args.max_pages):
                        if per_field[field] >= args.target_per_field:
                            break
                        offset = page * PAGE_SIZE
                        url = search_url(keyword, function, offset, args.experience)
                        if not robots.is_allowed(url):
                            print(f"  robots.txt disallows {url}, skipping")
                            break
                        data = fetch_json_cached(http, url, cache_dir / cache_name(keyword, function, offset, args.experience))
                        total = data.get("count", total)
                        jobs = data.get("jobs") or []
                        page_flags = []
                        for job in jobs:
                            jid = job.get("id")
                            jf = assign_field(job.get("name", ""), job.get("function", ""))
                            relevant = jf in TARGET_FIELDS
                            page_flags.append(jf == field)
                            if jid in kept:
                                if keyword not in kept[jid]["search_keywords"]:
                                    kept[jid]["search_keywords"].append(keyword)
                                continue
                            if relevant:
                                kept[jid] = extract_job(job, jf, keyword)
                                per_field[jf] += 1
                                rejected.pop(jid, None)
                            elif jid not in rejected:
                                rejected[jid] = {"job_id": jid, "title": job.get("name"), "function": job.get("function"),
                                                 "assigned_field": jf, "keyword": keyword,
                                                 "reason": "out-of-scope field" if jf != "Other" else "no field rule matched"}
                        recent = (recent + [page_flags])[-2:]
                        last_two = [x for p in recent for x in p]
                        relevance = sum(last_two) / len(last_two) if last_two else 0.0
                        if len(jobs) < PAGE_SIZE or (total is not None and offset + PAGE_SIZE >= total):
                            break  # no more results
                        if page >= 1 and relevance < args.min_relevance:
                            break  # results drifted off-topic
                    print(f"[{field}] '{keyword}' ({function}): {total} results | "
                          f"{field}: {per_field[field]} jobs | total kept {len(kept)}")
    except BlockedError as e:
        print(f"\nSTOPPED: {e}\nKalibrr refused the request. Wait 30-60+ minutes before re-running;"
              "\ncached pages are kept, so a re-run continues where it stopped.")
    finally:
        write_outputs(kept, rejected, out_dir)
        print("\nJobs per field:")
        for f in TARGET_FIELDS:
            print(f"  {f:<32} {per_field[f]}")
        print(f"Kept {len(kept)} jobs, rejected {len(rejected)}, {http.requests_made} new requests this run.")
        print(f"Outputs: {out_dir/'interim'/'kalibrr_jobs.csv'} and {out_dir/'interim'/'kalibrr_rejected.csv'}")


if __name__ == "__main__":
    sys.exit(main())