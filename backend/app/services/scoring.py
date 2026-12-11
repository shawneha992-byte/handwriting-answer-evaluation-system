"""Deterministic, type-aware scoring. AI transcribes; this module awards marks."""
import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher
from app.core.config import settings

NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")

def normalize_text(value: str) -> str:
    s = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    s = re.sub(r"^(?:answer|ans|option)\s*[:=.)-]?\s*", "", s)
    s = re.sub(r"[^\w]+", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()

def norm_mcq(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper().replace("OPTION", "").replace("ANSWER", "").replace("ANS", ""))

def to_number(value: str) -> float | None:
    raw = str(value or "").replace(",", "")
    m = NUM.search(raw)
    if not m: return None
    t = m.group(0)
    try:
        if "/" in t:
            a,b=t.split("/"); return float(a)/float(b) if float(b) else None
        return float(t)
    except (ValueError, ZeroDivisionError): return None

def _date(value: str):
    s=str(value or "").strip()
    for fmt in ("%d/%m/%Y","%d-%m-%Y","%Y-%m-%d","%d.%m.%Y","%B %d, %Y","%d %B %Y","%b %d, %Y"):
        try: return datetime.strptime(s,fmt).date()
        except ValueError: pass
    return None

def _date_parts(value: str):
    """(day, month, year) with None for any part the text does not contain: '1947', '26/01' and '26/01/1950' all work."""
    s = str(value or "").strip()
    if re.fullmatch(r"\d{4}", s):
        return (None, None, int(s))
    m = re.fullmatch(r"(\d{1,2})\s*[/.\-]\s*(\d{1,2})", s)
    if m:
        return (int(m[1]), int(m[2]), None)
    d = _date(s)
    if d:
        return (d.day, d.month, d.year)
    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)(?:,?\s+(\d{4}))?", s) or re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?", s)
    if m:
        a, b, y = m.group(1), m.group(2), m.group(3)
        day, name = (int(a), b) if a.isdigit() else (int(b), a)
        for fmt in ("%B", "%b"):
            try:
                return (day, datetime.strptime(name, fmt).month, int(y) if y else None)
            except ValueError:
                pass
    return None

def _alternatives(key: str) -> list[str]:
    # Teacher may enter accepted alternatives separated by ||, |, or semicolon.
    return [x.strip() for x in re.split(r"\s*(?:\|\||\||;)\s*", str(key or "")) if x.strip()] or [str(key or "").strip()]

def is_correct(qtype: str, given: str, key: str) -> bool:
    typ=str(qtype or "").casefold().replace("_", "")
    candidates=_alternatives(key)
    if typ in {"numeric","number"}:
        a=to_number(given)
        return a is not None and any((b:=to_number(k)) is not None and abs(a-b)<=settings.NUMERIC_TOLERANCE for k in candidates)
    if typ in {"truefalse","boolean"}:
        aliases={"true":"true","t":"true","yes":"true","1":"true","false":"false","f":"false","no":"false","0":"false"}
        a=aliases.get(normalize_text(given),normalize_text(given))
        return any(a==aliases.get(normalize_text(k),normalize_text(k)) for k in candidates)
    if typ in {"date"}:
        a=_date_parts(given)
        if a is None: return False
        # Every part the key contains must match; a key without a year ('26/01') accepts any year the student adds.
        return any((kp:=_date_parts(k)) is not None and all(kc is None or kc==ac for kc,ac in zip(kp,a)) for k in candidates)
    if typ in {"formula","equation"}:
        compact=lambda x: re.sub(r"\s+", "", unicodedata.normalize("NFKC",str(x or "")).casefold()).replace("×","*").replace("÷","/").replace("−","-")
        return any(compact(given)==compact(k) for k in candidates)
    if typ in {"mcq"}:
        a=norm_mcq(given)
        return bool(a) and any(a==norm_mcq(k) for k in candidates)
    # FillBlank, ShortAnswer, Matching and textual key types: tolerant match against every accepted alternative.
    a=normalize_text(given)
    return bool(a) and any(_text_match(a, normalize_text(k)) for k in candidates)

_ARTICLES = {"a", "an", "the"}

def _text_match(a: str, b: str) -> bool:
    """Exact, or the same words ignoring articles/plurals, or a spelling slip in a longer word. Numbers must match exactly."""
    if a == b:
        return True
    if not a or not b or re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    wa = [w for w in a.split() if w not in _ARTICLES]
    wb = [w for w in b.split() if w not in _ARTICLES]
    if len(wa) != len(wb):
        return False
    def same(x, y):
        if x == y or x.rstrip("s") == y.rstrip("s"):
            return True
        # one-letter slips only in words of 6+ letters, so 'form'/'farm' or 'east'/'west' never pass
        return len(x) >= 6 and len(y) >= 6 and SequenceMatcher(None, x, y).ratio() >= 0.88
    return all(same(x, y) for x, y in zip(wa, wb))

_PAIR = re.compile(r"([a-z0-9]+)\s*(?:-|\u2013|\u2014|:|=|>|\u2192|to)+\s*([a-z0-9]+)", re.I)

def matching_pairs(text: str) -> dict[str, str]:
    """'a-iv, b-i' / 'a) iv  b) i' / 'a:4' -> {'a': 'iv', 'b': 'i'}. Roman and arabic numerals are treated alike."""
    romans = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10"}
    t = re.sub(r"([a-z0-9])\s*[).]\s*(?=[a-z0-9])", r"\1-", str(text or "").casefold())
    return {k: romans.get(v, v) for k, v in _PAIR.findall(t)}

def partial_fraction(qtype: str, given: str, key: str) -> float:
    """Share of a multi-part answer that is right (matching pairs). 0.0 when the type has no parts."""
    if str(qtype or "").casefold() != "matching":
        return 0.0
    expected = matching_pairs(key)
    if len(expected) < 2:
        return 0.0
    got = matching_pairs(given)
    return sum(1 for k, v in expected.items() if got.get(k) == v) / len(expected)

def score_answer(question, given, confidence, negative_marking: float) -> tuple[str, float]:
    if given is None or (confidence is not None and confidence < settings.MIN_CONFIDENCE): return "unreadable", 0.0
    if str(given).strip()=="": return "unanswered", 0.0
    if is_correct(question.type, given, question.correct_answer): return "correct", float(question.marks)
    share = partial_fraction(question.type, given, question.correct_answer)
    if share > 0: return "partial", round(float(question.marks) * share, 2)   # 3 of 4 pairs right = 3/4 of the marks
    return "wrong", float(negative_marking)
