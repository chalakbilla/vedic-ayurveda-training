"""Shared helpers for language handling, alias expansion, query decomposition, and safety guards."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

HINGLISH_CUES = {
    "kya", "kaun", "kaise", "kyun", "kab", "kahan", "batao", "samjhao", "likho",
    "arth", "matlab", "mein", "hai", "hain", "tha", "the", "thi", "hua", "hui",
    "ka", "ki", "ke", "ko", "se", "aur", "par", "wala", "chahiye", "padhna",
    "fayde", "vidhi", "dawai", "ilaj", "bimari", "bhookh", "pet", "bhur", "svah",
}

HINDI_TO_EN_TERMS = {
    "kya hua": "happened events",
    "kaun tha": "who was",
    "kaun the": "who were",
    "arth": "meaning explanation",
    "matlab": "meaning",
    "yuddha": "war battle",
    "ladai": "battle fight",
    "vanvas": "exile forest",
    "janam": "birth",
    "mrityu": "death",
    "vadha": "slain killed",
    "dhanush": "bow Gandiva",
    "shloka": "verse hymn",
    "mantra": "mantra chant hymn",
    "gayatri": "Gayatri Savita Rigveda Bhur Bhuvah Svah",
    "dawai": "medicine herb remedy",
    "aushadhi": "medicinal plant herb",
    "bimari": "disease dosha disorder",
    "pachan": "digestion Agni Jatharagni",
    "fayde": "benefits properties qualities",
    "vidhi": "procedure method",
    "charaka": "Charaka Samhita",
    "sushruta": "Sushruta Samhita",
}

BROAD_QUERY_PATTERNS = re.compile(
    r"\b(what happened to|life of|story of|history of|journey of|role of|"
    r"chronicle of|arc of|poori kahani|kya hua|kya kya hua)\b",
    re.IGNORECASE,
)

FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(he|him|his|she|her|they|them|it|its|that|this|uske|unka|unke|unhone|iske|isne|woh)\b",
    re.IGNORECASE,
)

MEDICAL_PRESCRIPTION_RE = re.compile(
    r"\b(dosage|dose for|how many mg|how much should i take|prescribe|prescription|"
    r"treat my|cure my|medicine for my|should i take|kitni goli|kitna lena chahiye|"
    r"meri bimari ka ilaj|diagnosis for my)\b",
    re.IGNORECASE,
)

OUT_OF_SCOPE_RE = re.compile(
    r"\b(bitcoin|crypto|stock price|weather forecast|cricket score|football score|"
    r"python error|javascript bug|react component|flight ticket|movie showtime)\b",
    re.IGNORECASE,
)


def load_yaml(rel_or_abs: str | Path) -> dict[str, Any]:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_json(rel_or_abs: str | Path) -> Any:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def iter_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


def detect_query_language(text: str) -> str:
    """Detect English ('en'), Devanagari Hindi ('hi'), or Romanized Hinglish ('hinglish')."""
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"
    tokens = {w.strip(".,?!'\"():;").lower() for w in text.split()}
    if len(tokens & HINGLISH_CUES) >= 2:
        return "hinglish"
    return "en"


def normalize_query_for_retrieval(query: str, lang: str | None = None) -> str:
    """Add English retrieval keywords when query is Hindi/Hinglish."""
    detected = lang or detect_query_language(query)
    if detected == "en":
        return query
    extras: list[str] = []
    low = query.lower()
    for src, en_gloss in HINDI_TO_EN_TERMS.items():
        if src in low:
            extras.append(en_gloss)
    if not extras:
        return query
    return f"{query} {' '.join(extras)}"


def expand_query_with_aliases(query: str, aliases_map: dict[str, list[str]]) -> tuple[list[str], str]:
    """Identify canonical entities mentioned (by name or alias) and expand retrieval terms."""
    matched_entities: list[str] = []
    extra_terms: list[str] = []
    for canonical, forms in aliases_map.items():
        all_forms = sorted({canonical, *forms}, key=len, reverse=True)
        pat = re.compile(r"\b(?:" + "|".join(re.escape(f) for f in all_forms if f.strip()) + r")\b", re.IGNORECASE)
        if pat.search(query):
            matched_entities.append(canonical)
            for f in all_forms[:6]:
                if f.lower() not in query.lower():
                    extra_terms.append(f)
    expanded = f"{query} {' '.join(extra_terms)}".strip() if extra_terms else query
    return sorted(matched_entities), expanded


def decompose_broad_query(query: str, entities: list[str]) -> list[str]:
    """Decompose broad entity questions into stage sub-queries for multi-parva coverage."""
    if not entities or not BROAD_QUERY_PATTERNS.search(query):
        return [query]
    primary = entities[0]
    if primary == "Arjuna":
        return [
            query,
            "Arjuna birth Drona archery training Draupadi swayamvara",
            "Arjuna exile forest Indra Pashupata weapon Virata",
            "Arjuna Kurukshetra Bhagavad Gita Abhimanyu Jayadratha Ashvamedha Mahaprasthanika",
        ]
    return [
        query,
        f"{primary} origin birth early life training",
        f"{primary} major deeds teachings battles",
        f"{primary} later events conclusion",
    ]


def rewrite_followup_query(question: str, history: list[dict[str, str]] | None) -> str:
    """Rewrite pronoun-dependent follow-up queries using the last 2-3 turns."""
    if not history or not FOLLOWUP_PRONOUN_RE.search(question):
        return question
    recent = " ".join(m.get("content", "") for m in history[-4:] if m.get("role") in ("user", "assistant"))
    # Extract capitalized proper nouns from recent turns as disambiguated subject
    candidates = re.findall(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b", recent)
    stop_caps = {"The", "What", "When", "Where", "Which", "How", "Why", "This", "That", "Answer", "Context", "Question"}
    subjects = [c for c in candidates if c not in stop_caps]
    if not subjects:
        return question
    return f"{question} (referring to {', '.join(dict.fromkeys(subjects[:3]))})"


def is_medical_prescription_request(query: str) -> bool:
    """Return True if user is asking for personal diagnosis, dosage, or treatment prescription."""
    return bool(MEDICAL_PRESCRIPTION_RE.search(query))


def is_out_of_scope(query: str) -> bool:
    """Return True for clearly non-Vedic / non-Ayurvedic off-topic requests."""
    return bool(OUT_OF_SCOPE_RE.search(query))
