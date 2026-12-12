"""Serverless chat engine for the Vercel deployment.

This is the retrieval + prompting logic from `aws_chat_app.py`, packaged so a Vercel
Python function can call it:

* retrieval runs inside the function (hash embeddings + BM25 + lexical reranker, NumPy only)
* generation is a call to the llama.cpp server running on the EC2 instance
* sources are returned as structured data so the UI can render the "Sources (RAG)" panel
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

from rag import ec2ctl
from rag.common import REPO_ROOT, iter_jsonl, rewrite_followup_query

LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "vedic-ayurveda-qwen3-4b")
LLM_TIMEOUT_S = int(os.environ.get("LLM_TIMEOUT_S", "240"))  # keep below the function's maxDuration

FRONTMATTER_NOISE = (
    "foreword",
    "mentor book",
    "dick alpert",
    "our goal is to universalize",
    "abbreviations",
    "—editor.",
    "introduction xxiii",
    "buck has omitted",
    "sanskrit ramayana has no such",
)

SYSTEM_PROMPT = (
    "You are a knowledgeable, accurate scholar of Ayurveda, Hindu scriptures "
    "(Ramayana, Mahabharata, Vedas, Puranas), and Vedic mantras in Hinglish. "
    "Answer the exact question asked clearly and concisely in 2-5 accurate sentences. "
    "If asked 'Who is X?' or 'Who was X?', state only verified identity, lineage/parents/spouse, and role from REFERENCE CONTEXT. "
    "NEVER invent reasons for exile, sage penances, curses, or extra plot details not stated in REFERENCE CONTEXT."
)

SMALLTALK = [
    (
        re.compile(r"\b(who are you|who r u|aap kon|aap kaun|tum kon|tum kaun|your name|aapka naam|tumhara naam|what are you)\b", re.I),
        "Main ek Vedic–Ayurveda sahayak hoon, jo Ayurveda, Ramayana, Mahabharata, Puranas aur Hinglish mantras ke baare mein "
        "indexed granthon ke aadhar par jawab deta hoon. Aap koi bhi sawal poochh sakte hain.",
    ),
    (
        re.compile(r"\b(how are you|how r u|kaise ho|kese ho|kaisa hai|kya haal|aap kaise)\b", re.I),
        "Main theek hoon, dhanyavad! Ayurveda, Vedas, Puranas ya mantras ke baare mein kya poochhna chahenge?",
    ),
    (
        re.compile(r"^\s*(hi|hello|hey|namaste|namaskar|pranam)\W*$", re.I),
        "Namaste! Ayurveda, Vedas ya mantras ke baare mein kya jaanna chahte hain?",
    ),
    (
        re.compile(r"^\s*(galat|wrong|incorrect|nahi|nahin|no|theek nahi|sahi nahi)\W*$", re.I),
        "Maaf kijiye. Kripya apna sawal thoda detail mein dobara poochhein, main behtar jawab dene ki koshish karunga.",
    ),
    (
        re.compile(r"^\s*(thanks|thank you|dhanyavad|shukriya|thx)\W*$", re.I),
        "Aapka swagat hai! Aur kuch poochhna ho to zaroor poochhein.",
    ),
]

NO_CONTEXT_REPLY = (
    "Mujhe indexed granthon mein iska pakka aadhar nahi mila. "
    "Kripya poora sawal poochhein, jaise: 'Who is Lakshmana?', 'Vata dosha kya hai?' ya 'Gayatri mantra Hinglish mein batao'."
)

EXTRA_STOPS = {
    "you", "your", "aap", "aapka", "kon", "kaun", "ho", "hai", "hain", "tum",
    "kya", "kaise", "kyun", "mujhe", "please", "give", "name", "say",
    "abot", "abt", "bare", "baare", "bareme", "tell", "info", "information",
}

BASE_STOPS = {
    "who", "what", "when", "where", "why", "how", "is", "was", "were", "are", "the", "a", "an", "in", "of",
    "and", "to", "for", "mein", "aur", "ka", "ki", "ke", "likho", "batao", "samjhao", "uska", "arth",
    "about", "tell", "me", "explain", "describe", "before", "becoming", "king", "actually",
}


class ChatError(Exception):
    """An error with an HTTP status and a stable machine-readable code for the UI."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def smalltalk(text: str) -> str | None:
    for pat, reply in SMALLTALK:
        if pat.search(text):
            return reply
    return None


def _collapse(w: str) -> str:
    return re.sub(r"(.)\1+", r"\1", w)


def _skeleton(word: str) -> str:
    """Rough phonetic key for transliterated Sanskrit/Hindi words (laxman == lakshmana)."""
    w = word.lower()
    for a_, b_ in (("ksh", "x"), ("kh", "k"), ("gh", "g"), ("ch", "c"), ("th", "t"), ("dh", "d"),
                   ("bh", "b"), ("ph", "f"), ("sh", "s"), ("w", "v"), ("z", "j")):
        w = w.replace(a_, b_)
    w = w.replace("h", "")
    if not w:
        return ""
    return _collapse(w[0] + re.sub(r"[aeiou]", "", w[1:]))


class ChatEngine:
    """Loads the retrieval index once per warm function instance."""

    def __init__(self) -> None:
        from rag.rerank import CrossEncoderReranker
        from rag.retrieve import HybridRetriever

        os.chdir(REPO_ROOT)  # relative paths in configs/rag.yaml resolve from the project root
        need = ["data/index/corpus_records.jsonl", "data/index/embeddings.npy", "data/structured/metadata/aliases.json"]
        missing = [n for n in need if not (REPO_ROOT / n).exists()]
        if not (REPO_ROOT / "data/index/bm25.json").exists() and not (REPO_ROOT / "data/index/bm25.pkl").exists():
            missing.append("data/index/bm25.json")
        if missing:
            raise ChatError(500, "index_missing", f"Search index files are missing (looked in {REPO_ROOT}): " + ", ".join(missing)
                            + ". Commit data/index/ and data/structured/metadata/aliases.json to the repo.")
        self.retriever = HybridRetriever("configs/rag.yaml")
        backend = str(self.retriever.embed_meta.get("backend", "hash"))
        if backend == "st":
            raise ChatError(
                500, "index_incompatible",
                "data/index was built with sentence-transformers embeddings, which cannot run in a serverless "
                "function. Rebuild it with: python -m rag.embed --backend hash && python -m rag.index --backend numpy",
            )
        self.reranker = CrossEncoderReranker("configs/rag.yaml", backend="lexical")

        self.vocab_freq: dict[str, int] = {}
        self.proper_nouns: set[str] = set()
        self.skeleton_index: dict[str, list[str]] = {}
        try:
            self._build_vocab()
        except Exception:
            pass  # spelling correction is optional

        self.glossary: list[tuple[str, str]] = self._load_glossary()
        mantra_path = REPO_ROOT / "data/structured/verses/hinglish_mantras.jsonl"
        self.mantras: list[dict[str, Any]] = list(iter_jsonl(mantra_path)) if mantra_path.exists() else []

    # --- corpus-learned spelling correction ---------------------------------
    def _build_vocab(self, min_freq: int = 5, min_cap_ratio: float = 0.8) -> None:
        freq: Counter = Counter()
        cap: Counter = Counter()
        for rec in self.retriever.records:
            if rec.get("level", "chunk") != "chunk":
                continue
            for t in re.findall(r"[A-Za-z]{3,}", rec.get("text", "")):
                lw = t.lower()
                freq[lw] += 1
                if t[0].isupper():
                    cap[lw] += 1
        proper = {w for w, f in freq.items() if f >= min_freq and cap[w] / f >= min_cap_ratio}
        index: dict[str, list[str]] = {}
        for w in proper:
            index.setdefault(_skeleton(w), []).append(w)
        for k in index:
            index[k].sort(key=lambda w: -freq[w])
        self.vocab_freq, self.proper_nouns, self.skeleton_index = dict(freq), proper, index

    def _canonicalize_names(self, q: str) -> str:
        import difflib

        if not self.vocab_freq:
            return q
        skip = BASE_STOPS | EXTRA_STOPS

        def fix(m: re.Match) -> str:
            w = m.group(0)
            lw = w.lower()
            if len(lw) < 3 or lw in skip or lw in self.proper_nouns:
                return w
            own_freq = self.vocab_freq.get(lw, 0)
            ca = _collapse(lw)
            for cand in self.skeleton_index.get(_skeleton(lw), [])[:5]:
                cb = _collapse(cand)
                if cand == lw or ca[0] != cb[0]:
                    continue
                if difflib.SequenceMatcher(None, ca, cb).ratio() < 0.6:
                    continue
                if own_freq >= 3 and self.vocab_freq[cand] < 20 * own_freq:
                    continue
                return cand.capitalize()
            return w

        return re.sub(r"[A-Za-z]+", fix, q)

    # --- curated lookups ----------------------------------------------------
    def _load_glossary(self) -> list[tuple[str, str]]:
        entries: list[tuple[str, str]] = []
        for ch in self.retriever.records:
            if ch.get("level", "chunk") != "chunk" or "ramayana" not in str(ch.get("work", "")).lower():
                continue
            text = ch.get("text", "")
            if ch.get("page", 0) in (23, 24, 25, 26, 28, 29, 30, 31) or "list of characters" in text.lower():
                for name, desc in re.findall(r"\b([A-Z][A-Z\s\-]{2,25})\.\s+([A-Z][^.\n]{4,140}\.)", text):
                    if not desc.rstrip(".").strip().isupper():
                        clean = "RAVANA" if name.strip() == "RA VANA" else name.strip()
                        entries.append((clean, desc.strip()))
        return entries

    def _lookup_character_summary(self, query: str) -> str:
        if not self.glossary:
            return ""
        tokens = {t for t in re.findall(r"[a-z]+", self._canonicalize_names(query).lower()) if len(t) >= 3}
        ignore = {"ramayana", "mahabharata", "who", "was", "were", "are", "and", "the", "king", "queen",
                  "prince", "before", "becoming", "actually", "about", "what", "how", "why"} | EXTRA_STOPS
        terms = [t for t in tokens if t not in ignore]
        exact: list[str] = []
        matched: list[str] = []
        for name, desc in self.glossary:
            nl, dl = name.lower(), desc.lower()
            line = f"{name.title()}: {desc}"
            if any(t == nl for t in terms):
                if line not in exact:
                    exact.append(line)
            elif any(re.search(rf"\b{re.escape(t)}\b", dl) for t in terms):
                if line not in matched:
                    matched.append(line)
        return "\n".join((exact + matched)[:8])

    def _lookup_mantra_card(self, query: str) -> tuple[str, dict[str, Any] | None]:
        ql = query.lower()
        for m in self.mantras:
            title = str(m.get("title", "")).lower()
            key = title.replace(" mantra", "").strip()
            id_words = [w for w in str(m.get("id", "")).split("-") if len(w) >= 5 and w != "mantra"]
            title_hit = bool(key) and len(key) >= 4 and re.search(rf"\b{re.escape(key)}\b", ql)
            id_hit = any(re.search(rf"\b{re.escape(w)}\b", ql) for w in id_words)
            if title_hit or id_hit:
                text = (
                    f"Title: {m.get('title')} ({m.get('source_reference')})\n"
                    f"Deity/Focus: {m.get('deity_or_focus')}\n"
                    f"Mantra (Hinglish): {m.get('mantra_hinglish')}\n"
                    f"Meaning: {m.get('meaning_hinglish')}\n"
                    f"Vidhi: {m.get('usage_vidhi_hinglish')}"
                )
                return text, m
        return "", None

    # --- retrieval ----------------------------------------------------------
    def build_context(self, query: str, history: list[dict[str, str]]) -> tuple[str, list[dict[str, Any]]]:
        norm_q = self._canonicalize_names(query)
        rewritten_q = self._canonicalize_names(rewrite_followup_query(norm_q, history))
        q_low = rewritten_q.lower()
        is_identity_q = any(p in q_low for p in ("who is ", "who was ", "who ", "about ", "kaun ", "kon ", "bare mein", "baare mein"))
        if not is_identity_q:
            words = re.findall(r"[a-z]+", q_low)
            if 0 < len(words) <= 4 and any(w in self.proper_nouns for w in words):
                is_identity_q = True

        mantra_text, mantra = self._lookup_mantra_card(rewritten_q)
        if mantra_text and mantra:
            src = {
                "work": "Curated Hinglish Mantras",
                "section": str(mantra.get("title", "")),
                "chapter": "",
                "page": "",
                "score": None,
                "snippet": str(mantra.get("meaning_hinglish", ""))[:260],
            }
            return f"[CURATED MANTRA]\n{mantra_text}", [src]

        char_bio = self._lookup_character_summary(rewritten_q) if is_identity_q else ""

        r = self.retriever.retrieve(rewritten_q, top_k=24)
        is_epic_q = any(w in q_low for w in ("rama", "sita", "ramayana", "mahabharata", "arjuna", "krishna", "ravana", "hanuman"))
        is_ayurveda_q = any(w in q_low for w in ("dosha", "vata", "pitta", "kapha", "ashwagandha", "ayurveda", "herb", "charaka", "sushruta", "rogi"))

        stops = BASE_STOPS | EXTRA_STOPS
        focus_terms = [t for t in re.findall(r"[a-z]+", self._canonicalize_names(query).lower()) if len(t) >= 3 and t not in stops]

        clean_chunks: list[dict[str, Any]] = []
        pre_chunks: list[dict[str, Any]] = []
        for c in r.get("chunks", []):
            txt_low = c.get("text", "").lower()
            cat_low = str(c.get("category", "")).lower()
            work_low = str(c.get("work", "")).lower()
            if any(noise in txt_low for noise in FRONTMATTER_NOISE):
                continue
            if is_epic_q and not is_ayurveda_q and ("charaka" in work_low or "sushruta" in work_low or "ayurveda" in cat_low):
                continue
            pre_chunks.append(c)
            if focus_terms and not any(
                re.search(rf"\b{re.escape(ft)}\b", txt_low) or re.search(rf"\b{re.escape(ft)}\b", work_low)
                for ft in focus_terms
            ):
                continue
            clean_chunks.append(c)
        if not clean_chunks:
            clean_chunks = pre_chunks

        top_c = self.reranker.rerank(r["expanded_query"], clean_chunks, top_k=6)
        if is_identity_q:
            bio_kws = ("list of characters", "father", "mother", "wife", "husband", "daughter", "son of",
                       "incarnation", "avatar", "king of", "prince", "was born", "pulastya", "visravas")
            for c in top_c:
                t = c.get("text", "").lower()
                c["rerank_score"] = float(c.get("rerank_score", 0.0)) + (0.35 if any(b in t for b in bio_kws) else 0.0)
            top_c.sort(key=lambda x: -x["rerank_score"])
        top_c = [c for c in top_c[:2] if float(c.get("rerank_score", 0.0)) >= 0.55]

        blocks: list[str] = []
        sources: list[dict[str, Any]] = []
        if char_bio:
            blocks.append(f"[CHARACTER GLOSSARY]\n{char_bio}")
            sources.append({
                "work": "Ramayana Character Glossary", "section": "", "chapter": "", "page": "23-25",
                "score": None, "snippet": char_bio.split("\n")[0][:260],
            })
        for i, c in enumerate(top_c[:1 if char_bio else 2], 1):
            work = c.get("work", "Text")
            sec = c.get("section", "")
            page = c.get("page", "")
            blocks.append(f"[{i}] ({work}, {sec}, p.{page}): {c['text'][:600]}")
            sources.append({
                "work": work,
                "section": sec,
                "chapter": c.get("chapter", ""),
                "page": page,
                "score": round(max(0.0, min(0.99, float(c.get("rerank_score", 0.0)))), 2),
                "snippet": re.sub(r"\s+", " ", c["text"]).strip()[:260],
            })
        return "\n\n".join(blocks), sources

    # --- generation ---------------------------------------------------------
    def answer(self, messages: list[dict[str, str]], use_rag: bool = True) -> dict[str, Any]:
        last_q = messages[-1]["content"]

        canned = smalltalk(last_q)
        if canned:
            return {"reply": canned, "tokens": 0, "latency_s": 0, "tok_per_s": 0, "sources": []}

        status = ec2ctl.get_status(check_llm=False)
        if status["state"] == "stopped":
            raise ChatError(409, "instance_off", "The model instance is off. Turn it on from the top bar, then ask again.")
        if status["state"] in ("pending", "stopping", "shutting-down") or not status["public_ip"]:
            raise ChatError(409, "instance_starting", f"The instance is {status['state']}. Please wait a moment and try again.")
        if status["state"] != "running":
            raise ChatError(409, "instance_off", f"The instance is {status['state']}.")

        msgs = messages[-5:]
        while msgs and msgs[0].get("role") != "user":
            msgs = msgs[1:]

        sources: list[dict[str, Any]] = []
        ctx = ""
        if use_rag and msgs:
            try:
                ctx, sources = self.build_context(last_q, msgs[:-1])
                rag_ok = True
            except Exception:
                ctx, sources, rag_ok = "", [], False
            if rag_ok and not ctx:
                return {"reply": NO_CONTEXT_REPLY, "tokens": 0, "latency_s": 0, "tok_per_s": 0, "sources": []}
            if ctx:
                msgs = [*msgs[:-1], {"role": "user", "content": f"REFERENCE CONTEXT:\n{ctx}\n\nQUESTION: {last_q}"}]

        payload = {
            "model": LLM_MODEL_NAME,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *msgs],
            "max_tokens": 500,
            "temperature": 0.05,
            "repeat_penalty": 1.08,
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"http://{status['public_ip']}:{ec2ctl.LLM_PORT}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as resp:
                res = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise ChatError(502, "llm_auth", "The model server rejected the API key (check LLM_API_KEY).") from exc
            raise ChatError(502, "llm_error", f"The model server returned HTTP {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise ChatError(
                503, "llm_loading",
                "The instance is on but the model is not answering yet. It can take a minute or two after start-up.",
            ) from exc
        dt = round(time.perf_counter() - t0, 2)

        reply = res["choices"][0]["message"]["content"]
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
        tokens = int(res.get("usage", {}).get("completion_tokens", 0))
        return {
            "reply": reply,
            "tokens": tokens,
            "latency_s": dt,
            "tok_per_s": round(tokens / max(dt, 0.01), 2),
            "sources": sources,
        }


_ENGINE: ChatEngine | None = None
_LOCK = threading.Lock()


def get_engine() -> ChatEngine:
    global _ENGINE
    if _ENGINE is None:
        with _LOCK:
            if _ENGINE is None:
                _ENGINE = ChatEngine()
    return _ENGINE
