"""Extract candidate dates from OCR text.

Design rules (from the project brief):
* Only explicit, documented formats are recognised.
* Ambiguous values (e.g. 03/04/2027) are returned with BOTH interpretations and
  status "ambiguous" -- the user must choose. Nothing is silently guessed.
* Missing year / month-year only / invalid dates are flagged, never "fixed".
* The keyword right before a date decides its type: use-by, best-before or
  manufacture. Unknown type -> the user chooses.
* The parser never saves anything. The caller must ask the user to confirm.

Supported formats
-----------------
  YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD                       (ISO-like)
  DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, DD MM YYYY, 2-digit years (-> 20YY)
  DD MON YYYY, DD MON YY, MON DD YYYY (English and French month names)
  MON YYYY, MM/YYYY                                        (month + year only)
  DD/MM, DD.MM  (no year)  -- only when a date keyword is right before it
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, asdict
from datetime import date

# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
MONTHS = {
    # English
    "JANUARY": 1, "JAN": 1, "FEBRUARY": 2, "FEB": 2, "MARCH": 3, "MAR": 3,
    "APRIL": 4, "APR": 4, "MAY": 5, "JUNE": 6, "JUN": 6, "JULY": 7, "JUL": 7,
    "AUGUST": 8, "AUG": 8, "SEPTEMBER": 9, "SEPT": 9, "SEP": 9, "OCTOBER": 10,
    "OCT": 10, "NOVEMBER": 11, "NOV": 11, "DECEMBER": 12, "DEC": 12,
    # French (accents are removed before matching)
    "JANVIER": 1, "JANV": 1, "FEVRIER": 2, "FEVR": 2, "FEV": 2, "MARS": 3,
    "AVRIL": 4, "AVR": 4, "MAI": 5, "JUIN": 6, "JUILLET": 7, "JUIL": 7,
    "AOUT": 8, "SEPTEMBRE": 9, "OCTOBRE": 10, "NOVEMBRE": 11, "DECEMBRE": 12,
}
_MONTH_RE = "|".join(sorted(MONTHS, key=len, reverse=True))

# Order matters only for readability; the NEAREST keyword before a date wins.
KEYWORDS = {
    "best_before": [
        "BEST BEFORE END", "BEST BEFORE", "BEST BY", "BBE", "BB",
        "A CONSOMMER DE PREFERENCE AVANT", "DE PREFERENCE AVANT", "DDM", "DLUO",
    ],
    "use_by": [
        "USE BY", "USE-BY", "EXPIRY DATE", "EXPIRY", "EXPIRES", "EXP DATE", "EXP",
        "A CONSOMMER JUSQU'AU", "A CONSOMMER JUSQU AU", "A CONSOMMER JUSQUAU",
        "DATE LIMITE", "DLC", "PEREMPTION",
    ],
    "manufacture": [
        "MFG DATE", "MFG", "MFD", "PRODUCTION DATE", "PROD", "PACKED ON", "PACKED",
        "PKD", "DATE DE FABRICATION", "FABRICATION", "FABRIQUE LE", "FAB",
    ],
}
KEYWORD_WINDOW = 40  # characters searched before a date for a keyword


@dataclass
class DateCandidate:
    text: str                      # text as matched in the (normalised) OCR output
    date: str | None               # ISO YYYY-MM-DD, or None if not determinable
    alternatives: list[str] = field(default_factory=list)  # ISO dates the user can pick
    date_type: str = "unknown"     # use_by | best_before | manufacture | unknown
    status: str = "ok"             # ok | ambiguous | missing_year | month_year_only | invalid
    note: str = ""
    start: int = 0
    end: int = 0

    def to_dict(self):
        data = asdict(self)
        data.pop("start")
        data.pop("end")
        return data


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalise_text(text: str) -> str:
    """Upper-case, remove accents and fix common OCR digit confusions.

    Confusions (O->0, I/l/|->1, S->5, B->8) are fixed only inside tokens that
    already contain at least 3 real digits, so words such as "BOIL" are untouched.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.upper().replace("’", "'")

    def _fix(match):
        token = match.group(0)
        if sum(ch.isdigit() for ch in token) < 3:
            return token
        return token.translate(str.maketrans({"O": "0", "I": "1", "L": "1", "|": "1",
                                              "S": "5", "B": "8"}))

    return re.sub(r"[0-9OIL|SB](?:[0-9OIL|SB./\-]){4,}[0-9OIL|SB]", _fix, text)


def _year(value: str) -> tuple[int, str]:
    if len(value) == 2:
        return 2000 + int(value), "Two-digit year read as 20" + value + "."
    return int(value), ""


def _safe_date(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _keyword_pattern(word: str) -> str:
    """OCR often drops or adds spaces and splits phrases over several lines:
    every space in a keyword matches any whitespace (or none), and apostrophes
    are optional."""
    parts = []
    for ch in word:
        if ch == " ":
            parts.append(r"\s*")
        elif ch == "'":
            parts.append(r"['\s]?")
        else:
            parts.append(re.escape(ch))
    return r"(?<![A-Z])" + "".join(parts) + r"(?![A-Z])"


_KEYWORD_RES = [(date_type, re.compile(_keyword_pattern(word)))
                for date_type, words in KEYWORDS.items() for word in words]
AFTER_WINDOW = 20   # characters searched AFTER a date if nothing is found before it


def detect_date_type(text: str, start: int, end: int | None = None) -> str:
    """Type of the nearest keyword just before the date.

    If there is none and `end` is given, look a little AFTER the date: EasyOCR
    sometimes returns text boxes out of order ("25/12/2027 EXP").
    """
    window = text[max(0, start - KEYWORD_WINDOW):start]
    best_type, best_pos = "unknown", -1
    for date_type, rx in _KEYWORD_RES:
        for m in rx.finditer(window):
            if m.end() > best_pos:
                best_type, best_pos = date_type, m.end()
    if best_type != "unknown" or end is None:
        return best_type

    after = text[end:end + AFTER_WINDOW]
    best_start = len(after) + 1
    for date_type, rx in _KEYWORD_RES:
        m = rx.search(after)
        if m and m.start() < best_start:
            best_type, best_start = date_type, m.start()
    return best_type


def _overlaps(span, taken):
    return any(span[0] < e and s < span[1] for s, e in taken)


# --------------------------------------------------------------------------- #
# Main API
# --------------------------------------------------------------------------- #
def find_date_candidates(raw_text: str, day_first: bool = True) -> list[DateCandidate]:
    text = normalise_text(raw_text)
    found: list[DateCandidate] = []
    taken: list[tuple[int, int]] = []

    def add(cand: DateCandidate):
        if _overlaps((cand.start, cand.end), taken):
            return
        taken.append((cand.start, cand.end))
        cand.date_type = detect_date_type(text, cand.start, cand.end)
        if cand.date_type == "manufacture":
            cand.note = (cand.note + " This looks like a production/packing date, "
                         "not an expiry date.").strip()
        found.append(cand)

    # 1) ISO-like: YYYY-MM-DD
    for m in re.finditer(r"(?<!\d)(\d{4})\s?([./\-])\s?(\d{1,2})\s?\2\s?(\d{1,2})(?!\d)", text):
        y, mo, d = int(m.group(1)), int(m.group(3)), int(m.group(4))
        dt = _safe_date(y, mo, d)
        add(DateCandidate(text=m.group(0), date=dt.isoformat() if dt else None,
                          alternatives=[dt.isoformat()] if dt else [],
                          status="ok" if dt else "invalid",
                          note="" if dt else "Not a valid calendar date.",
                          start=m.start(), end=m.end()))

    # 2) Numeric day/month/year with a consistent separator.
    #    Spaces are accepted as separator only with a 4-digit year ("12 03 2027"),
    #    otherwise lot numbers such as "12 3 45" would look like dates.
    numeric_patterns = [
        r"(?<![\d./\-])(\d{1,2})\s?([./\-])\s?(\d{1,2})\s?\2\s?(\d{4}|\d{2})(?![\d./\-])",
        r"(?<![\d./\-])(\d{2})( )(\d{2}) (\d{4})(?![\d./\-])",
    ]
    numeric_matches = [m for p in numeric_patterns for m in re.finditer(p, text)]
    for m in numeric_matches:
        a, b = int(m.group(1)), int(m.group(3))
        y, note = _year(m.group(4))
        dmy = _safe_date(y, b, a)   # a = day,   b = month
        mdy = _safe_date(y, a, b)   # a = month, b = day
        if dmy and mdy and dmy != mdy:
            primary, other = (dmy, mdy) if day_first else (mdy, dmy)
            add(DateCandidate(
                text=m.group(0), date=None,
                alternatives=[primary.isoformat(), other.isoformat()],
                status="ambiguous",
                note=(note + " Day and month could be swapped: please choose.").strip(),
                start=m.start(), end=m.end()))
        elif dmy or mdy:
            dt = dmy or mdy
            if dmy is None:
                note = (note + " Read as month/day (US order) because the first "
                        "number cannot be a month.").strip()
            add(DateCandidate(text=m.group(0), date=dt.isoformat(), alternatives=[dt.isoformat()],
                              status="ok", note=note, start=m.start(), end=m.end()))
        else:
            add(DateCandidate(text=m.group(0), date=None, status="invalid",
                              note="Not a valid calendar date.", start=m.start(), end=m.end()))

    # 3) Day + month name (+ optional year): "12 MAR 2027", "05 JUIN 27", "12-MAR-27"
    for m in re.finditer(r"(?<!\d)(\d{1,2})\s?[./\- ]?\s?(" + _MONTH_RE + r")(?![A-Z])"
                         r"(?:\s?[./\-, ]?\s?(\d{4}|\d{2})(?!\d))?", text):
        d, mo = int(m.group(1)), MONTHS[m.group(2)]
        if m.group(3):
            y, note = _year(m.group(3))
            dt = _safe_date(y, mo, d)
            add(DateCandidate(text=m.group(0), date=dt.isoformat() if dt else None,
                              alternatives=[dt.isoformat()] if dt else [],
                              status="ok" if dt else "invalid",
                              note=note if dt else "Not a valid calendar date.",
                              start=m.start(), end=m.end()))
        else:
            add(DateCandidate(text=m.group(0), date=None, status="missing_year",
                              note="No year found: please enter the full date.",
                              start=m.start(), end=m.end()))

    # 4) Month name + day + year (US style): "MAR 12 2027", "MARCH 12, 2027"
    for m in re.finditer(r"(?<![A-Z])(" + _MONTH_RE + r")\s?[./\- ]?\s?(\d{1,2})\s?,?\s?(\d{4})(?!\d)", text):
        mo, d, y = MONTHS[m.group(1)], int(m.group(2)), int(m.group(3))
        dt = _safe_date(y, mo, d)
        add(DateCandidate(text=m.group(0), date=dt.isoformat() if dt else None,
                          alternatives=[dt.isoformat()] if dt else [],
                          status="ok" if dt else "invalid",
                          note="" if dt else "Not a valid calendar date.",
                          start=m.start(), end=m.end()))

    # 5) Month name + year only: "MAR 2027", "JUIN 2027"
    for m in re.finditer(r"(?<![A-Z])(" + _MONTH_RE + r")\s?[./\- ]?\s?(\d{4})(?!\d)", text):
        add(DateCandidate(text=m.group(0), date=None, status="month_year_only",
                          note=(f"Only month and year ({MONTHS[m.group(1)]:02d}/{m.group(2)}) "
                                "were found. Labels like this often mean the end of that "
                                "month, but please enter the exact day yourself."),
                          start=m.start(), end=m.end()))

    # 6) Numeric month/year only: "03/2027"
    for m in re.finditer(r"(?<![\d./\-])(\d{1,2})\s?[./\-]\s?(\d{4})(?![\d./\-])", text):
        mo = int(m.group(1))
        if 1 <= mo <= 12:
            add(DateCandidate(text=m.group(0), date=None, status="month_year_only",
                              note=(f"Only month and year ({mo:02d}/{m.group(2)}) were found. "
                                    "Please enter the exact day yourself."),
                              start=m.start(), end=m.end()))

    # 7) Day/month without year -- only right after a date keyword, otherwise
    #    numbers such as "1.5 L" or "4/6 pcs" would become false dates.
    for m in re.finditer(r"(?<![\d./\-])(\d{1,2})\s?[./]\s?(\d{1,2})(?![\d./\-])", text):
        if detect_date_type(text, m.start()) == "unknown":
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 31 and 1 <= b <= 12:
            add(DateCandidate(text=m.group(0), date=None, status="missing_year",
                              note="No year found: please enter the full date.",
                              start=m.start(), end=m.end()))

    found.sort(key=lambda c: c.start)
    return found


def parse_ocr_text(raw_text: str, day_first: bool = True) -> dict:
    """Return everything the UI needs; NEVER a final decision.

    parser_status:
      no_date              -> nothing usable; manual entry
      single_candidate     -> exactly one clear expiry-like date (still needs confirmation)
      multiple_candidates  -> several dates; the user picks
      needs_clarification  -> ambiguous / missing year / month-year only / invalid
    """
    candidates = find_date_candidates(raw_text or "", day_first=day_first)
    relevant = [c for c in candidates if c.date_type != "manufacture"]
    clear = [c for c in relevant if c.status == "ok"]

    if not candidates:
        status = "no_date"
    elif len(relevant) > 1:
        status = "multiple_candidates"
    elif len(clear) == 1:
        status = "single_candidate"
    else:
        status = "needs_clarification"

    suggested = None
    if status == "single_candidate":
        suggested = candidates.index(clear[0])

    return {
        "raw_text": raw_text or "",
        "candidates": [c.to_dict() for c in candidates],
        "parser_status": status,
        "suggested_index": suggested,
        "requires_confirmation": True,   # always: OCR never saves a date on its own
    }
