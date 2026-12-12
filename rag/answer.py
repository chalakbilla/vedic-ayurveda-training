"""Phase 6 & 11: Single prompt-only RAG inference entry point returning verified cited answers."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from rag.common import (
    REPO_ROOT,
    detect_query_language,
    is_medical_prescription_request,
    is_out_of_scope,
    load_yaml,
    rewrite_followup_query,
)
from rag.index import tokenize_lexical
from rag.rerank import CrossEncoderReranker
from rag.retrieve import HybridRetriever
from rag.verify import verify_answer


def build_context_prompt(question: str, chunks: list[dict[str, Any]], entity_cards: list[dict[str, Any]] | None = None) -> str:
    """Format retrieved chunks in the exact training-matched CONTEXT + QUESTION template without truncating QUESTION."""
    blocks: list[str] = []
    if entity_cards:
        for ec in entity_cards[:1]:
            blocks.append(f"[SUMMARY CARD] {ec['text'][:600]}")
    char_budget = 6500
    used_chars = sum(len(b) for b in blocks)
    for idx, ch in enumerate(chunks[:4], start=1):
        block = f"[{idx}] ({ch['work']}, {ch['section']}, ch. {ch['chapter']}, p. {ch['page']}): {ch['text']}"
        if blocks and used_chars + len(block) > char_budget:
            break
        blocks.append(block)
        used_chars += len(block)
    return "CONTEXT:\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def extractive_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    lang: str,
    refusal_msg: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic grounded synthesis when no local LLM runtime is loaded (CPU dev/eval mode)."""
    if not chunks:
        return refusal_msg, []

    q_toks = {t for t in tokenize_lexical(question) if len(t) >= 3}
    top_ch = chunks[0]
    if float(top_ch.get("rerank_score", 0.0)) < 0.08:
        return refusal_msg, []

    citations_out: list[dict[str, Any]] = []
    lines: list[str] = []

    for ch in chunks[:3]:
        sents = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", re.sub(r"\s+", " ", ch["text"]).strip())
            if len(s.strip().split()) >= 5
        ]
        if not sents:
            continue
        best_sent = max(sents, key=lambda s: len(q_toks & set(tokenize_lexical(s))))
        if len(q_toks & set(tokenize_lexical(best_sent))) == 0 and ch is not chunks[0]:
            continue
        quote = best_sent[:220].rstrip()
        cite_str = f"[{ch['work']}, {ch['section']}, ch. {ch['chapter']}]"
        lines.append(f"{best_sent} {cite_str} \"{quote}\"")
        citations_out.append({
            "chunk_id": ch["chunk_id"],
            "work": ch["work"],
            "section": ch["section"],
            "chapter": ch["chapter"],
            "page": ch["page"],
            "quote": quote,
        })

    if not lines:
        return refusal_msg, []

    prefix = ""
    if lang == "hinglish":
        prefix = "Prapt granthon ke aadhar par (Based on retrieved texts):\n"
    elif lang == "hi":
        prefix = "प्राप्त ग्रंथों के आधार पर:\n"
    return prefix + "\n\n".join(lines), citations_out


_HF_CACHE: dict[tuple[str, str, bool], tuple[Any, Any]] = {}


def _resolve_adapter_source(gen_cfg: dict[str, Any]) -> str | None:
    """Resolve local adapter_dir, Kaggle input adapter directory, or optional HF Hub repo."""
    rel_adapter = gen_cfg.get("adapter_dir", "")
    if rel_adapter:
        local_dir = REPO_ROOT / rel_adapter
        if local_dir.exists() and (local_dir / "adapter_config.json").exists():
            return str(local_dir)
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        cands = [p.parent for p in kaggle_input.rglob("adapter_config.json") if "checkpoint-" not in str(p.parent)]
        if cands:
            return str(cands[0])
    hub_id = gen_cfg.get("hub_adapter_id")
    if hub_id and os.environ.get("HF_TOKEN"):
        return str(hub_id)
    return None


def _get_hf_model_and_tokenizer(gen_cfg: dict[str, Any]):
    """Load and cache Qwen3-4B (+ optional LoRA adapter) across repeated RAG queries."""
    import inspect
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_name = gen_cfg.get("base_model", "Qwen/Qwen3-4B")
    adapter_source = _resolve_adapter_source(gen_cfg)
    use_4bit = bool(gen_cfg.get("use_4bit", True)) and torch.cuda.is_available()
    cache_key = (base_name, adapter_source or "", use_4bit)
    if cache_key in _HF_CACHE:
        return _HF_CACHE[cache_key]

    hf_token = os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(base_name, trust_remote_code=False, token=hf_token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0} if torch.cuda.is_available() else None,
        "trust_remote_code": False,
        "token": hf_token,
    }
    dtype_val = torch.float16 if torch.cuda.is_available() else torch.float32
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    load_kwargs["dtype" if "dtype" in sig.parameters else "torch_dtype"] = dtype_val
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["attn_implementation"] = "sdpa"

    model = AutoModelForCausalLM.from_pretrained(base_name, **load_kwargs)
    if adapter_source:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_source, token=hf_token)
    model.eval()
    _HF_CACHE[cache_key] = (model, tok)
    return model, tok


def generate_with_hf(system_prompt: str, user_prompt: str, gen_cfg: dict[str, Any]) -> str:
    """Generate an answer using cached Qwen3-4B (+ optional LoRA adapter)."""
    import torch

    model, tok = _get_hf_model_and_tokenizer(gen_cfg)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    try:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tok(rendered, return_tensors="pt", truncation=True, max_length=2560).to(model.device)
    temp = float(gen_cfg.get("temperature", 0.1))
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(gen_cfg.get("max_new_tokens", 512)),
        "do_sample": temp > 0.1,
        "repetition_penalty": 1.12,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
    }
    if temp > 0.1:
        gen_kwargs["temperature"] = temp
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    return tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


_GGUF_LOCK = threading.Lock()


def _resolve_model_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


@lru_cache(maxsize=1)
def _load_gguf_model(model_path: str, lora_path: str, n_ctx: int, n_threads: int):
    """Keep the CPU model resident; reloading it for every question is prohibitively slow."""
    from llama_cpp import Llama  # type: ignore

    kwargs: dict[str, Any] = {
        "model_path": model_path,
        "n_ctx": n_ctx,
        "n_threads": n_threads,
        "verbose": False,
    }
    if lora_path:
        kwargs["lora_path"] = lora_path
    return Llama(**kwargs)


def generate_with_gguf(system_prompt: str, user_prompt: str, gen_cfg: dict[str, Any]) -> str:
    """Generate an answer using a resident CPU GGUF model and optional GGUF LoRA adapter."""
    configured_path = os.getenv("GGUF_MODEL_PATH", gen_cfg["gguf_path"])
    model_path = _resolve_model_path(configured_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {model_path}")

    configured_lora = os.getenv("GGUF_LORA_PATH", "").strip()
    lora_path = str(_resolve_model_path(configured_lora)) if configured_lora else ""
    if lora_path and not Path(lora_path).is_file():
        raise FileNotFoundError(f"GGUF LoRA adapter file not found: {lora_path}")

    n_ctx = int(os.getenv("LLM_CONTEXT_LENGTH", "4096"))
    n_threads = max(1, int(os.getenv("LLM_CPU_THREADS", str(os.cpu_count() or 1))))
    llm = _load_gguf_model(str(model_path), lora_path, n_ctx, n_threads)
    with _GGUF_LOCK:
        resp = llm.create_chat_completion(
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            max_tokens=int(gen_cfg.get("max_new_tokens", 512)),
            temperature=float(gen_cfg.get("temperature", 0.1)),
        )
    return resp["choices"][0]["message"]["content"].strip()


class RagPipeline:
    """Reusable RAG answering pipeline holding retriever and reranker in memory."""

    def __init__(self, config_path: str = "configs/rag.yaml", llm_backend: str = "auto") -> None:
        self.cfg = load_yaml(config_path)
        self.gen_cfg = self.cfg["generation"]
        self.retriever = HybridRetriever(config_path)
        self.reranker = CrossEncoderReranker(config_path)
        self.llm_backend = llm_backend

    def answer(
        self,
        question: str,
        lang: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        detected_lang = lang or detect_query_language(question)
        refusal_msg = self.gen_cfg.get("refusal_message", "Not found in the provided texts.")

        if is_out_of_scope(question):
            return {
                "answer": self.gen_cfg.get("out_of_scope_message", refusal_msg),
                "citations": [],
                "verified": True,
                "language": detected_lang,
                "rewritten_query": question,
            }

        if is_medical_prescription_request(question):
            disclaimer = self.gen_cfg.get("medical_disclaimer", "")
            return {
                "answer": (
                    "I cannot prescribe personal medical treatments, diagnoses, or dosages. "
                    f"I can only explain traditional concepts from classical Ayurvedic texts. {disclaimer}"
                ).strip(),
                "citations": [],
                "verified": True,
                "language": detected_lang,
                "rewritten_query": question,
            }

        rewritten = rewrite_followup_query(question, history)
        ret = self.retriever.retrieve(rewritten, top_k=int(self.cfg["retrieval"].get("rerank_top_k", 8)) * 2, lang=detected_lang)
        top_chunks = self.reranker.rerank(
            ret["expanded_query"],
            ret["chunks"],
            top_k=int(self.cfg["retrieval"].get("rerank_top_k", 8)),
        )
        entity_cards = [c for c in ret["candidates"] if c.get("level") == "entity"]
        prompt = build_context_prompt(question, top_chunks, entity_cards=entity_cards)
        system_prompt = self.gen_cfg["system_prompt"]

        backend = self.llm_backend
        if backend == "auto":
            gguf_path = REPO_ROOT / self.gen_cfg.get("gguf_path", "")
            adapter_path = REPO_ROOT / self.gen_cfg.get("adapter_dir", "")
            if gguf_path.exists():
                backend = "gguf"
            elif adapter_path.exists():
                backend = "hf"
            else:
                backend = "extractive"

        citations: list[dict[str, Any]] = []
        if backend == "gguf":
            ans_text = generate_with_gguf(system_prompt, prompt, self.gen_cfg)
        elif backend == "hf":
            ans_text = generate_with_hf(system_prompt, prompt, self.gen_cfg)
        else:
            ans_text, citations = extractive_grounded_answer(ret["normalized_query"], top_chunks, detected_lang, refusal_msg)

        check = verify_answer(ans_text, top_chunks)
        raw_llm_verified = bool(check["verified"]) and not bool(check.get("is_abstention"))
        fallback_used = False
        if not check["verified"] and backend in ("gguf", "hf"):
            retry_prompt = prompt + "\n\nIMPORTANT: Every quoted span MUST appear verbatim inside the CONTEXT above, or reply 'Not found in the provided texts.'"
            ans_text = generate_with_gguf(system_prompt, retry_prompt, self.gen_cfg) if backend == "gguf" else generate_with_hf(system_prompt, retry_prompt, self.gen_cfg)
            check = verify_answer(ans_text, top_chunks)
            raw_llm_verified = bool(check["verified"]) and not bool(check.get("is_abstention"))
            if not check["verified"]:
                ext_ans, ext_cites = extractive_grounded_answer(ret["normalized_query"], top_chunks, detected_lang, refusal_msg)
                if ext_cites:
                    candidate = f"{ans_text.strip()}\n\nSupporting Citation:\n{ext_ans}" if ans_text.strip() else ext_ans
                    cand_check = verify_answer(candidate, top_chunks)
                    if cand_check["verified"]:
                        ans_text = candidate
                        check = cand_check
                    else:
                        ans_text = ext_ans
                        check = verify_answer(ans_text, top_chunks)
                    citations = ext_cites
                    fallback_used = True
                else:
                    ans_text = refusal_msg
                    citations = []

        if not citations and not check.get("is_abstention"):
            for ch in top_chunks[:3]:
                citations.append({
                    "chunk_id": ch["chunk_id"],
                    "work": ch["work"],
                    "section": ch["section"],
                    "chapter": ch["chapter"],
                    "page": ch["page"],
                    "quote": ch["text"][:180],
                })

        # Add brief traditional-knowledge disclaimer on Ayurveda responses
        if any(ch.get("category") == "ayurveda" for ch in top_chunks[:2]) and not check.get("is_abstention"):
            ans_text = f"{ans_text}\n\nNote: {self.gen_cfg.get('medical_disclaimer', '')}".strip()

        return {
            "answer": ans_text,
            "citations": citations,
            "verified": check["verified"],
            "raw_llm_verified": raw_llm_verified,
            "fallback_used": fallback_used,
            "language": detected_lang,
            "rewritten_query": rewritten,
            "retrieved_chunk_ids": [c["chunk_id"] for c in top_chunks],
        }


def answer_question(
    question: str,
    lang: str | None = None,
    history: list[dict[str, str]] | None = None,
    config_path: str = "configs/rag.yaml",
) -> dict[str, Any]:
    """Single prompt-only public entry point required by Section 11."""
    return RagPipeline(config_path=config_path).answer(question, lang=lang, history=history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--question", required=True)
    parser.add_argument("--lang", default=None)
    parser.add_argument("--backend", choices=["auto", "extractive", "hf", "gguf"], default="auto")
    args = parser.parse_args()

    res = RagPipeline(config_path=args.config, llm_backend=args.backend).answer(args.question, lang=args.lang)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
