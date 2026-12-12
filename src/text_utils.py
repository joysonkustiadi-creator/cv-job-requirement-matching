"""
Shared text cleaning for the CV and Job Matching project.

Used by:
- 02_build_requirements.ipynb  (job requirement lines)
- 03_build_cv_sentences.ipynb  (CV evidence sentences)

Everything here is rule-based and deterministic, so the same input always gives the
same output. The rules came from looking at real Kalibrr postings; check the review
files the notebooks write and adjust the patterns here if you see mistakes.
"""

import html
import re

from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# 1. Turning raw text / HTML into lines
# ---------------------------------------------------------------------------
BULLET_CHARS = "•▪●◦►✓✔➢■□◆"
NUMBERING = r"^\s*(\(?\d{1,2}[\.\)]|\(?[a-zA-Z][\.\)](?=\s)|\\?[-–•·*▪●○►✓✔➢>■□◆]+|\+(?=\s))\s*"


def looks_like_html(text: str) -> bool:
    return bool(re.search(r"<\s*(p|li|ul|ol|br|div|h\d|span|strong|b)\b", text or "", re.I))


def html_to_lines(fragment: str) -> list:
    """One <li>/<p>/<div> leaf becomes one line; <br> also breaks lines."""
    if not fragment:
        return []
    # A newline inside HTML source is just a space when the page is shown. Some resumes are
    # hard-wrapped inside one <li>, so splitting on it would cut sentences in half.
    fragment = re.sub(r"[\r\n]+", " ", fragment)
    soup = BeautifulSoup(fragment, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    blocks = soup.find_all(["li", "p", "h1", "h2", "h3", "h4", "h5", "div", "td"])
    leaves = [b for b in blocks if not b.find(["li", "p", "div", "td"])] or [soup]
    lines = []
    for b in leaves:
        lines.extend(b.get_text(" ").split("\n"))
    return _tidy(lines)


def text_to_lines(text: str) -> list:
    """Plain text or HTML -> list of non-empty lines. Inline bullets ('a • b') are split."""
    if not isinstance(text, str) or not text.strip():
        return []
    if looks_like_html(text):
        return html_to_lines(text)
    return _tidy(text.replace("\r", "\n").split("\n"))


def _tidy(raw_lines) -> list:
    out = []
    for part in raw_lines:
        for piece in re.split(f"[{BULLET_CHARS}]", part):
            t = re.sub(r"\s+", " ", html.unescape(piece)).strip(" \t-*·")
            # markdown emphasis / headings
            t = re.sub(r"^#+\s*", "", t)
            t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
            if t:
                out.append(t)
    return out


def clean_line(s: str) -> str:
    """Light cleaning: strip numbering/bullets and trailing punctuation. Casing and typos are kept."""
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(NUMBERING, "", s)
    s = re.sub(r"[\s;,\.]+$", "", s)
    return s.strip()


def split_long_line(text: str, max_words: int = 40) -> list:
    """Split a long paragraph into sentences; short lines are returned unchanged."""
    if len(text.split()) <= max_words:
        return [text]
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# 2. Finding the requirements section inside a full job description
#    (Kalibrr gives qualifications separately; most other sources give one long text)
# ---------------------------------------------------------------------------
_HEAD_PREFIX = r"(?:(?:the|our|your|key|basic|minimum|required|preferred|additional|desired|technical|job|general|other)\s+)*"

REQ_HEADINGS = [
    r"requirements?", r"qualifications?", r"skills?", r"experience", r"skills (?:and|&) experience",
    r"experience (?:and|&) skills", r"requirements (?:and|&) qualifications", r"qualifications (?:and|&) skills",
    r"what you(?:'|’)?ll (?:need|bring)", r"what you (?:will )?(?:need|bring)", r"what we(?:'|’)?re looking for",
    r"what we are looking for", r"who you are", r"about you", r"your profile", r"must[- ]haves?", r"nice[- ]to[- ]haves?",
    r"bonus(?: points)?", r"you have", r"you bring", r"you might also have", r"(?:the )?ideal candidate",
    r"competenc(?:y|ies)", r"kualifikasi", r"persyaratan", r"syarat", r"kriteria", r"keahlian", r"kualifikasi (?:dan|&) persyaratan",
]
OTHER_HEADINGS = [
    r"responsibilit(?:y|ies)", r"key responsibilities", r"what you(?:'|’)?ll do", r"what you will do", r"duties",
    r"(?:about )?the role", r"about the (?:job|company|team)", r"about us", r"job description", r"description",
    r"overview", r"benefits?", r"perks", r"what we offer", r"compensation", r"salary", r"pay(?: range)?",
    r"equal (?:employment )?opportunit(?:y|ies)(?: employer)?", r"how to apply", r"location", r"who we are",
    r"why join us", r"our culture", r"the team", r"additional information", r"tanggung jawab", r"deskripsi(?: pekerjaan)?",
    r"job responsibilities", r"day to day", r"a day in the life",
    r"(?:role|position|job) summary", r"summary",
]
REQ_HEADING_RE = re.compile(r"^" + _HEAD_PREFIX + r"(?:" + "|".join(REQ_HEADINGS) + r")$")
OTHER_HEADING_RE = re.compile(r"^" + _HEAD_PREFIX + r"(?:" + "|".join(OTHER_HEADINGS) + r")$")


def _heading_key(line: str) -> str:
    t = line.lower().strip()
    t = re.sub(r"[:：\-–—]+$", "", t).strip()
    t = re.sub(r"[^\w\s'’&/-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def heading_type(line: str):
    """'req' or 'other' when the whole line is a section heading, else None.

    Also accepts a short line that ENDS in a capitalised heading plus a colon, e.g.
    "Cybersecurity Analyst - Insider Risk Analytics Qualifications:".
    """
    words = line.split()
    if len(words) > 8:
        return None
    key = _heading_key(line)
    if REQ_HEADING_RE.match(key):
        return "req"
    if OTHER_HEADING_RE.match(key):
        return "other"
    if line.rstrip().endswith((":", "：")) and words[-1][:1].isupper():
        key_words = key.split()
        for n in (3, 2, 1):
            tail = " ".join(key_words[-n:])
            if len(key_words) > n and REQ_HEADING_RE.match(tail):
                return "req"
            if len(key_words) > n and OTHER_HEADING_RE.match(tail):
                return "other"
    return None


# Headings written inside a paragraph, e.g. "... decisions. Key Responsibilities: Collect ...".
# Only Capitalised headings right after a sentence end, so "document requirements: take notes"
# inside a bullet is NOT split. "Experience" alone is left out on purpose (too common in sentences).
_INLINE_PREFIX = r"(?:(?:Key|Basic|Minimum|Required|Preferred|Additional|Desired|Technical|Job|General|Other|Your|Our)\s+)*"
_INLINE_HEADS = (r"(?:Requirements?|Qualifications?|Skills(?:\s+(?:and|&)\s+Experience)?|Responsibilities|Duties|Benefits|Perks"
                 r"|(?:Role|Position|Job)\s+Summary|What\s+[Ww]e\s+[Oo]ffer|What\s+[Yy]ou(?:'|’)?ll\s+(?:[Nn]eed|[Bb]ring|[Dd]o)"
                 r"|About\s+(?:[Uu]s|[Tt]he\s+(?:[Rr]ole|[Cc]ompany|[Tt]eam|[Jj]ob))|Nice[- ][Tt]o[- ][Hh]ave|Must[- ][Hh]aves?"
                 r"|Kualifikasi|Persyaratan|Tanggung\s+[Jj]awab)")
INLINE_HEADING_RE = re.compile(r"(?:(?<=[.!?;)\]])|(?<=[.!?;)\]]\s))\s*(" + _INLINE_PREFIX + _INLINE_HEADS + r")\s*[:：]\s*")


def split_inline_headings(lines: list) -> list:
    """Put headings that sit inside a paragraph on their own line."""
    out = []
    for line in lines:
        pos = 0
        for m in INLINE_HEADING_RE.finditer(line):
            before = line[pos:m.start()].strip()
            if before:
                out.append(before)
            out.append(m.group(1) + ":")
            pos = m.end()
        rest = line[pos:].strip()
        if rest:
            out.append(rest)
    return out


def extract_requirement_lines(lines: list):
    """Keep the lines under requirement-type headings until a non-requirement heading starts.

    Returns (requirement_lines, found_heading). If no requirement heading exists we return
    an empty list instead of guessing: taking the whole description would mix in
    responsibilities, benefits and company text.
    """
    out, in_req, found = [], False, False
    for line in split_inline_headings(lines):
        h = heading_type(line)
        if h == "req":
            in_req, found = True, True
            continue
        if h == "other":
            in_req = False
            continue
        if in_req:
            out.append(line)
    return out, found


# ---------------------------------------------------------------------------
# 3. Classifying requirement lines (keep only real skill requirements)
# ---------------------------------------------------------------------------
HEADER_WORDS = {"requirements", "requirement", "qualifications", "qualification", "kualifikasi", "persyaratan",
                "syarat", "education", "experience", "soft skills", "soft skill", "hard skills", "hard skill",
                "technical skills", "technical skill", "skills", "skill", "general requirements", "nice to have",
                "preferred", "preferred qualifications", "minimum qualifications", "basic qualifications",
                "what we are looking for", "who you are", "kriteria", "keahlian", "pendidikan", "pengalaman",
                "must have", "a plus", "would be a plus", "bonus", "bonus points", "plus point",
                "nilai tambah", "diutamakan", "language proficiency"}

LOGISTICS = (r"\b(domisili|berdomisili|domicile|domiciled|reside|residing|based in|ditempatkan|penempatan|placement|relocat\w*|usia|umur|years old|"
             r"maks(imal)?\.? ?\d{2} ?(tahun|th)|kendaraan|motor pribadi|vehicle|sim ?[abc]\b|driving licen[cs]e|"
             r"jenis kelamin|gender|\bpria\b|\bwanita\b|\bmale\b|\bfemale\b|gaji|salary|wfo|work from office|"
             r"on-?site|shift|immediate(ly)?|segera|bergabung|join (immediately|asap)|asap|penampilan|appearance|"
             r"tinggi badan|height|belum menikah|unmarried|single|kontrak|contract|bpjs|lokasi kerja|work location|"
             r"skck|vaksin|vaccin\w*|freelance basis|part[- ]time|full[- ]time|akhir pekan|weekend|hari libur|"
             r"on-?call|lembur|overtime|bekerja di lapangan|field work|"
             # common in US/international postings
             r"authori[sz]ed to work|work authori[sz]ation|(visa|immigration) sponsorship|require sponsorship|"
             r"without sponsorship|\bvisa\b|background check|drug (test|screen)\w*|"
             r"security clearance|clearance|travel (up to|required)|\d+% travel|lift (up to )?\d+|pounds|lbs|"
             r"equal opportunity|regardless of (race|gender)|reasonable accommodation|e-verify|"
             r"citizen(ship)?|green card|commut\w*)\b")

EDUCATION = (r"(\b(s1|s2|s3|d3|d4|sma|smk|smu|ipk|gpa)\b|bachelor|master'?s|degree|sarjana|lulusan|"
             r"graduate (from|of|in)|fresh ?grad\w*|pendidikan|diploma|jurusan|major in|majoring|"
             r"computer science or|informatics or|teknik informatika|sistem informasi|\beducation\b|"
             r"equivalent (combination|experience)|\bb\.?s\.?\b|\bm\.?s\.?\b|\bph\.?d\b)")

YEARS = r"(\d+(\.\d+)?\s*(\+|-|–|to|sampai|hingga|s/d)?\s*\d*\s*\+?\s*(tahun|thn|years?|yrs?)\b|pengalaman minimal|minimal pengalaman)"

EXPERIENCE_FILLER = set("""minimum minimal min at least of experience experienced pengalaman kerja bekerja work working in at di bidang
memiliki punya have has having a an the related relevant yang sebagai as field similar position positions role roles posisi
relevan atau or and dan with dengan professional industry preferably diutamakan proven track record hands-on solid strong
plus is are be must required wajib minimum. year years tahun professionally professional total overall""".split())

TOOL_TERMS = (r"\b(sql|mysql|postgres\w*|mongodb|redis|oracle|python|java|javascript|typescript|php|golang|go|kotlin|swift|"
              r"c\+\+|c#|\.net|r|excel|power ?bi|tableau|looker|spark|hadoop|airflow|dbt|kafka|tensorflow|pytorch|"
              r"scikit-learn|pandas|figma|adobe|photoshop|illustrator|canva|react|vue|angular|node(\.?js)?|laravel|"
              r"django|flask|spring|flutter|docker|kubernetes|aws|gcp|azure|git|linux|jira|selenium|cypress|postman|"
              r"api|rest|graphql|seo|sem|google analytics|ga4|meta ads|tiktok|wazuh|burp suite|wireshark|kali linux|"
              r"siem|firewall|ccna|cisco|ms office|microsoft office|word|powerpoint|snowflake|bigquery|databricks|"
              r"terraform|jenkins|html|css|sketch|matlab|sas|spss|nosql|etl|ci/cd)\b")


def has_tool_term(text: str) -> bool:
    return re.search(TOOL_TERMS, text.lower()) is not None


# Lines that describe the company, the benefits or the applicant in the first person are not skills.
NOT_REQUIREMENT = (r"^(we|we're|we are|our|us|i|i'm|i am|my|join us|about us)\b|\b(we offer|we provide|you will receive|"
                   r"our (team|culture|company|mission|values|client|clients|benefits)|equal opportunity|privacy policy|"
                   r"apply now|how to apply|vacation|paid time off|health insurance|salary range|compensation|"
                   r"one of the (world|leading|largest)|is an? (leading|global|world)|headquartered|founded in)\b|"
                   r"^(connectivity|location|work location|working hours|benefits|perks|salary)\b")


def classify_requirement_line(text: str) -> str:
    """header / not_requirement / too_long / logistics / education / years_only / too_short / requirement."""
    t = text.lower().strip()
    if re.search(NOT_REQUIREMENT, t) or t.endswith(":"):
        return "not_requirement"    # company text, benefits, or a list intro cut off at ":"
    if len(t.split()) > 40:
        return "too_long"           # usually several sentences of company text in one line
    t_nocolon = t.rstrip(" :")
    if t_nocolon in HEADER_WORDS or heading_type(text) or (t.endswith(":") and len(t.split()) <= 6):
        return "header"
    tool = has_tool_term(t)
    if re.search(LOGISTICS, t):
        return "logistics"
    if re.search(EDUCATION, t) and not tool:
        return "education"
    if re.search(YEARS, t) and not tool:
        rest = re.sub(YEARS, " ", t)
        content = [w for w in re.findall(r"[a-z0-9+#/.]+", rest) if w not in EXPERIENCE_FILLER]
        if len(content) < 2:
            return "years_only"
    if len(t.split()) <= 2 and not tool:
        return "too_short"          # e.g. "Computer Science", "Teamwork"
    return "requirement"


def mentions_years(text: str) -> bool:
    return re.search(YEARS, text.lower()) is not None


# ---------------------------------------------------------------------------
# 4. Privacy masking, bundled lines, rough language tag, normalisation
# ---------------------------------------------------------------------------
EMAIL = r"[\w.+-]+@[\w-]+\.[\w.]+"
PHONE = r"(\+?\d{1,3}[\s-]?)?(\(?\d{2,4}\)?[\s-]?)\d{3,4}[\s-]?\d{3,5}\b"
URL = r"(https?://\S+|www\.\S+|\b(linkedin|github)\.com/\S*)"


def mask_contacts(text: str) -> str:
    text = re.sub(EMAIL, "[EMAIL]", text)
    text = re.sub(URL, "[URL]", text, flags=re.I)
    # phone numbers: only digit runs with at least 9 digits, so years like "2019 - 2023" survive
    def _phone(m):
        return "[PHONE]" if len(re.sub(r"\D", "", m.group(0))) >= 9 else m.group(0)
    return re.sub(PHONE, _phone, text)


def is_bundled(text: str) -> bool:
    t = text.lower()
    commas = t.count(",") + t.count(" / ")
    has_conj = re.search(r"\b(and|dan|or|atau|serta|&)\b", t) is not None
    return commas >= 2 or (commas >= 1 and has_conj)


ID_WORDS = set("dan yang dengan untuk memiliki mampu kemampuan pengalaman minimal dapat dalam atau bersedia menguasai baik serta memahami bisa".split())
EN_WORDS = set("and the with for experience ability strong knowledge skills of in to a is understanding able good".split())


def rough_lang(text: str) -> str:
    """Word-list heuristic for EDA only; not a real language detector."""
    w = re.findall(r"[a-z]+", text.lower())
    i, e = sum(x in ID_WORDS for x in w), sum(x in EN_WORDS for x in w)
    if i > e:
        return "id"
    if e > i:
        return "en"
    return "mixed/unknown"


def normalize(text: str) -> str:
    """Key for exact-duplicate detection (lowercase, punctuation removed)."""
    t = text.lower()
    t = re.sub(r"[^\w\s+#]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------------------
# 5. Classifying CV lines (keep only lines that can be evidence of a skill)
# ---------------------------------------------------------------------------
CV_SECTIONS = {
    "summary": r"summary|profile|professional summary|about me|objective|career objective|ringkasan|profil|tentang saya",
    "experience": r"(work |professional |employment |internship )?experience|work history|employment history|internships?|pengalaman( kerja)?",
    "projects": r"projects?|academic projects?|personal projects?|proyek|portfolio",
    "education": r"education|academic background|pendidikan|riwayat pendidikan",
    "skills": r"(technical |hard |soft |core )?skills?|skill highlights|competenc(y|ies)|keahlian|kemampuan|tools|technologies|tech stack",
    "certifications": r"certifications?|certificates?|licen[cs]es|courses?|training|sertifikasi|pelatihan",
    "organizations": r"organi[sz]ations?|organi[sz]ational experience|leadership|volunteer(ing)?( experience)?|activities|extracurricular|(pengalaman )?organisasi|kepanitiaan",
    "awards": r"awards?|achievements?|honou?rs|prestasi|penghargaan",
    "languages": r"languages?|bahasa",
    "other": r"interests|hobbies|references|accomplishments|additional information|publications|contact|personal (details|information)|data diri",
}
_CV_SECTION_RE = {k: re.compile(r"^(" + v + r")$") for k, v in CV_SECTIONS.items()}

# whole month words only (a loose "des\w*" would also match "designer")
MONTHS = (r"(january|february|march|april|may|june|july|august|september|october|november|december|"
          r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|januari|februari|maret|mei|juni|juli|agustus|"
          r"oktober|desember|agu|agt|okt|des)\.?(?![a-z])")
DATE_ONLY = re.compile(r"^[\s\(\)\-–—/,.:|]*((" + MONTHS + r"|\d{1,2}|\d{4}|present|current|now|sekarang|saat ini|to|until|s/d|sampai)[\s\(\)\-–—/,.:|]*)+$", re.I)
PERSONAL = r"\b(born|date of birth|tanggal lahir|tempat,? tanggal lahir|religion|agama|marital status|status pernikahan|nationality|kewarganegaraan|gender|jenis kelamin)\b"


def cv_section_of(line: str):
    """Canonical section name if the line is a CV section header, else None."""
    if len(line.split()) > 5:
        return None
    key = _heading_key(line)
    for name, rx in _CV_SECTION_RE.items():
        if rx.match(key):
            return name
    return None


def classify_cv_line(text: str) -> str:
    """header / contact / personal / date / too_short / evidence."""
    t = text.strip()
    low = t.lower()
    if cv_section_of(t):
        return "header"
    if re.search(r"\[(EMAIL|PHONE|URL|NAME|ADDRESS|ID)\]", t):
        stripped = re.sub(r"\[(EMAIL|PHONE|URL|NAME|ADDRESS|ID)\]|[|,;:\-–•\s]", "", t)
        if len(stripped) < 25:
            return "contact"
    if re.search(PERSONAL, low):
        return "personal"
    if DATE_ONLY.match(low):
        return "date"
    words = re.findall(r"\w[\w+#./-]*", t)
    if len(words) < 3 and not has_tool_term(low):
        return "too_short"
    if t.isupper() and len(words) <= 6 and not has_tool_term(low):
        return "header"          # e.g. a job title or company name in capitals
    return "evidence"