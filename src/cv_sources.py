"""
CV loaders and sentence building.

Two kinds of CVs, kept apart on purpose:
- public   resumes from a public dataset (main training / validation pool)
- volunteer your friends' CVs, anonymised, used ONLY as a held-out "real users" test

Every loader returns:  cv_id, cv_source, dataset, category, raw_lines
build_cv_sentences() turns that into one row per line, with its CV section and line type.
"""

import re
from pathlib import Path

import pandas as pd

from text_utils import (classify_cv_line, clean_line, cv_section_of, looks_like_html, html_to_lines,
                        mask_contacts, split_long_line, text_to_lines)

TEXT_CANDIDATES = ["Resume_str", "Text", "text", "resume", "Resume", "resume_text", "content"]
HTML_CANDIDATES = ["Resume_html", "html", "resume_html"]
CATEGORY_CANDIDATES = ["Category", "category", "label", "job_category", "Job Category"]
ID_CANDIDATES = ["ID", "id", "resume_id"]


def _pick(df, candidates, wanted, required=True):
    if wanted:
        if wanted not in df.columns:
            raise KeyError(f"column '{wanted}' not found. Available: {df.columns.tolist()}")
        return wanted
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"none of {candidates} found. Available: {df.columns.tolist()} - pass the name explicitly")
    return None


def resume_text_to_lines(text: str) -> list:
    """Some dumps (e.g. LiveCareer Resume_str) lost their newlines and separate sections
    with long runs of spaces; treat 3+ spaces as a line break in that case."""
    if not isinstance(text, str):
        return []
    if looks_like_html(text):
        return html_to_lines(text)
    if text.count("\n") < len(text) / 300:
        text = re.sub(r" {3,}", "\n", text)
    return text_to_lines(text)


# ---------------------------------------------------------------------------
# Public resumes
# ---------------------------------------------------------------------------
def load_public_resumes(path, dataset: str, text_col=None, html_col=None, category_col=None, id_col=None,
                        keep_categories=None) -> pd.DataFrame:
    """Read a public resume CSV. Prefers the HTML column when present (it keeps the layout)."""
    df = pd.read_csv(path)
    html_c = _pick(df, HTML_CANDIDATES, html_col, required=False)
    text_c = _pick(df, TEXT_CANDIDATES, text_col, required=html_c is None)
    cat_c = _pick(df, CATEGORY_CANDIDATES, category_col)
    id_c = _pick(df, ID_CANDIDATES, id_col, required=False)
    if keep_categories is not None:
        df = df[df[cat_c].isin(keep_categories)].copy()
    src = df[html_c] if html_c else df[text_c]
    out = pd.DataFrame({
        "cv_id": [f"{dataset}_{x}" for x in (df[id_c] if id_c else range(len(df)))],
        "cv_source": "public",
        "dataset": dataset,
        "category": df[cat_c].astype(str).values,
        "raw_lines": [resume_text_to_lines(t) for t in src],
    })
    print(f"{dataset}: {len(out)} resumes (text from '{html_c or text_c}', category from '{cat_c}')")
    return out


# ---------------------------------------------------------------------------
# Volunteer CVs (PDF / DOCX / TXT) with anonymisation
# ---------------------------------------------------------------------------
def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".docx":
        import docx                                   # pip install python-docx
        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.extend(cell.text for cell in row.cells)
        return "\n".join(parts)
    if suffix == ".pdf":
        try:
            import pdfplumber                         # better layout; optional
            with pdfplumber.open(str(path)) as pdf:
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
        except ImportError:
            from pypdf import PdfReader               # pip install pypdf
            return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    raise ValueError(f"unsupported file type: {path.name}")


ADDRESS = r"\b(jl\.?|jln\.?|jalan|rt\s*\.?\s*\d+|rw\s*\.?\s*\d+|kec\.|kel\.|kecamatan|kelurahan|kabupaten|kab\.|kode pos|no\.\s*\d+[a-z]?\b.*\b(blok|block))"
STUDENT_ID = r"\b(nim|npm|nis|student id|student number|no\.? induk)\b\W*\d{6,14}"


def anonymise(text: str, names: list) -> str:
    """Mask student IDs, contacts, addresses, then names (full and each part of 3+ letters).
    Order matters: emails must be masked before names, or 'budi.santoso@...' stops looking like an email."""
    text = re.sub(STUDENT_ID, lambda m: m.group(1) + " [ID]", text, flags=re.I)
    text = mask_contacts(text)
    parts = set()
    for n in names:
        n = n.strip()
        if n:
            parts.add(n)
            parts.update(p for p in re.split(r"\s+", n) if len(p) >= 3)
    for p in sorted(parts, key=len, reverse=True):     # longest first, so full names go before parts
        text = re.sub(r"\b" + re.escape(p) + r"\b", "[NAME]", text, flags=re.I)
    lines = []
    for line in text.split("\n"):
        lines.append("[ADDRESS]" if re.search(ADDRESS, line, flags=re.I) else line)
    return "\n".join(lines)


def anonymise_volunteer_folder(raw_dir: Path, names_csv: Path, anon_dir: Path, id_map_csv: Path) -> pd.DataFrame:
    """Write one anonymised .txt per CV (V001.txt, ...) for manual review.

    names_csv (private, never shared): columns file_name, names  (names separated by ';',
    e.g. "Budi Santoso; Budi; Santoso"). Files without a row are still masked for contacts,
    but then names are NOT masked - the review step must catch that.
    """
    raw_dir, anon_dir = Path(raw_dir), Path(anon_dir)
    anon_dir.mkdir(parents=True, exist_ok=True)
    names = {}
    if Path(names_csv).exists():
        nm = pd.read_csv(names_csv)
        names = {r.file_name: str(r.names).split(";") for r in nm.itertuples()}
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx", ".txt"))
    rows = []
    for i, f in enumerate(files, 1):
        cv_id = f"V{i:03d}"
        text = anonymise(read_document(f), names.get(f.name, []))
        (anon_dir / f"{cv_id}.txt").write_text(text, encoding="utf-8")
        rows.append({"cv_id": cv_id, "file_name": f.name, "names_masked": f.name in names,
                     "chars": len(text), "name_placeholders": text.count("[NAME]")})
    id_map = pd.DataFrame(rows)
    Path(id_map_csv).parent.mkdir(parents=True, exist_ok=True)
    id_map.to_csv(id_map_csv, index=False)            # private: links V001 to a real file
    return id_map


def load_volunteer_cvs(anon_dir: Path) -> pd.DataFrame:
    """Read the REVIEWED anonymised .txt files."""
    files = sorted(Path(anon_dir).glob("V*.txt"))
    return pd.DataFrame({
        "cv_id": [f.stem for f in files],
        "cv_source": "volunteer",
        "dataset": "volunteer",
        "category": "volunteer",
        "raw_lines": [text_to_lines(f.read_text(encoding="utf-8")) for f in files],
    })


# ---------------------------------------------------------------------------
# Lines -> sentences
# ---------------------------------------------------------------------------
def build_cv_sentences(cvs: pd.DataFrame) -> pd.DataFrame:
    """One row per CV line, with the CV section it sits in and its line type.
    Only line_type == 'evidence' is used later; the rest is kept for the audit trail."""
    rows = []
    for cv in cvs.itertuples():
        section = "unknown"
        for line_no, raw in enumerate(cv.raw_lines):
            sec = cv_section_of(raw)
            if sec:
                section = sec
            text = mask_contacts(clean_line(raw))
            if not text:
                continue
            ltype = classify_cv_line(text)
            pieces = split_long_line(text) if ltype == "evidence" else [text]
            for piece in pieces:
                rows.append({"cv_id": cv.cv_id, "cv_source": cv.cv_source, "dataset": cv.dataset,
                             "category": cv.category, "line_no": line_no, "section": section,
                             "text": piece, "line_type": ltype, "n_words": len(piece.split())})
    return pd.DataFrame(rows)
