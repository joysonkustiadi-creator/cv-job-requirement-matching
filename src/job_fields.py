"""
Job field rules, shared by scrape_kalibrr.py and the cleaning notebook,
so both always assign fields in exactly the same way.

assign_field(title, function) returns one of the field names below or "Other".
The title decides; Kalibrr's `function` guards ambiguous words
(e.g. "engineer" or "QA" only count as Software for IT jobs).
Rules are checked in order and the first match wins.
"""

import re

IT_FUNCTION = "IT and Software"

# Fields we want in the dataset (CS and CS-adjacent). Marketing still has a rule
# below so such jobs are recognised and rejected, not mislabeled.
TARGET_FIELDS = ["Software", "Data and AI", "Cybersecurity",
                 "Product and Business Analysis", "UI/UX Design"]

# Titles that are never in scope: teaching, admin data entry, drivers, and
# field-sales "marketing" (leasing / car-loan agents).
EXCLUDE = (r"\b(teacher|guru|tutor|lecturer|dosen|pengajar|data entry|driver|kurir|courier|"
           r"marketing agency|dana tunai|leaseback|mortgage|credit marketing|cabang|branch)\b")

FIELD_RULES = [
    # (field, title pattern, only for IT-function jobs?)
    ("Cybersecurity", r"\b(security|cyber ?security|cyber|soc|siem|penetration|pentest(er)?|infosec|red team|blue team|"
                      r"data protection|governance risk|grc|it governance)\b", False),
    ("UI/UX Design", r"(\b(ui|ux|uiux|user experience|user interface)\b.*\b(design|designer|researcher|writer)\b|"
                     r"\bproduct designer\b|\binteraction designer\b|\bui/ux\b|\bux researcher\b)", False),
    ("Software", r"\b(qa|quality assurance|tester|test engineer|sdet)\b", True),
    ("Product and Business Analysis", r"\b(business analyst|product analyst|solution analyst|product manager|"
                                      r"product owner|product management|it business)\b", True),
    # strong data terms count for any function; weak ones ("data", "ai", "bi") only for IT jobs
    ("Data and AI", r"\b(data (analyst|scientist|engineer|warehouse)|machine learning|artificial intelligence|ai engineer|"
                    r"business intelligence|analytics|scientist|nlp|computer vision|llm)\b", False),
    ("Data and AI", r"\b(data|ml|ai|bi|dwh)\b", True),
    ("Software", r"\b(software|developer|programmer|programer|back ?-?end|front ?-?end|full ?-?stack|android|ios|"
                 r"flutter|react|devops)\b", False),
    ("Software", r"\b(engineer|engineering|system analyst|systems analyst|web|mobile|it support|network|cloud|sre|"
                 r"database|dba|odoo|sap|erp|application|infrastructure|infrastucture|administrator|it specialist|apps)\b", True),
    ("Marketing", r"\b(digital marketing|online marketing|performance marketing|social media|seo|sem|content|copywriter|"
                  r"brand|branding|campaign|marketing communication|marketing research|marketing planner|kol|influencer)\b", False),
]


def assign_field(title: str, function: str) -> str:
    t = (title or "").lower()
    if re.search(EXCLUDE, t):
        return "Other"
    for field, pattern, needs_it in FIELD_RULES:
        if needs_it and function != IT_FUNCTION:
            continue
        if re.search(pattern, t):
            return field
    return "Other"