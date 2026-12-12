"""Phase 3: Cross-encoder reranker with lightweight lexical fallback for CPU environments."""

from __future__ import annotations

import argparse
from typing import Any

from rag.common import load_yaml
from rag.index import tokenize_lexical


def lexical_cross_score(query: str, doc_text: str) -> float:
    """Fast CPU fallback scoring phrase proximity, token coverage, and entity overlap."""
    q_toks = tokenize_lexical(query)
    if not q_toks:
        return 0.0
    d_toks = set(tokenize_lexical(doc_text))
    overlap = sum(1 for t in q_toks if t in d_toks) / len(q_toks)
    # Bonus for contiguous 2-gram phrase matches
    bigrams = [f"{q_toks[i]} {q_toks[i+1]}" for i in range(len(q_toks) - 1)]
    d_flat = " ".join(tokenize_lexical(doc_text))
    bigram_bonus = sum(0.15 for bg in bigrams if bg in d_flat)
    return float(overlap + min(0.6, bigram_bonus))


class CrossEncoderReranker:
    """Rerank retrieved candidate chunks using BAAI/bge-reranker-v2-m3 or CPU lexical blend."""

    def __init__(self, config_path: str = "configs/rag.yaml", backend: str = "auto") -> None:
        self.cfg = load_yaml(config_path)
        self.ret_cfg = self.cfg["retrieval"]
        self.model_name = self.ret_cfg.get("rerank_model", "BAAI/bge-reranker-v2-m3")
        self.model = None
        if backend in ("auto", "cross_encoder"):
            try:
                import torch

                if backend == "cross_encoder" or torch.cuda.is_available():
                    from sentence_transformers import CrossEncoder
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    self.model = CrossEncoder(self.model_name, device=device)
            except Exception:
                if backend == "cross_encoder":
                    raise
                self.model = None

    def rerank(self, query: str, candidates: list[dict[str, Any]], top_k: int | None = None) -> list[dict[str, Any]]:
        """Return top-K reranked records sorted by descending relevance score."""
        if not candidates:
            return []
        k = int(top_k or self.ret_cfg.get("rerank_top_k", 8))

        if self.model is not None:
            pairs = [(query, c["text"]) for c in candidates]
            scores = self.model.predict(pairs)
            scored = []
            for c, s in zip(candidates, scores):
                item = dict(c)
                item["rerank_score"] = float(s)
                scored.append(item)
        else:
            scored = []
            for c in candidates:
                item = dict(c)
                lex = lexical_cross_score(query, f"{c.get('work','')} {c.get('section','')} {c['text']}")
                rrf = float(c.get("rrf_score", 0.0))
                item["rerank_score"] = 0.65 * lex + 0.35 * min(1.0, rrf * 20.0)
                scored.append(item)

        scored.sort(key=lambda x: (-x["rerank_score"], x.get("record_id", x.get("chunk_id", ""))))
        return scored[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    from rag.retrieve import HybridRetriever

    ret = HybridRetriever(args.config).retrieve(args.query, top_k=args.top_k * 2)
    reranked = CrossEncoderReranker(args.config).rerank(args.query, ret["chunks"], top_k=args.top_k)
    for idx, ch in enumerate(reranked, start=1):
        print(f"[{idx}] {ch['chunk_id']} score={ch['rerank_score']:.4f} | {ch['work']} | {ch['text'][:120]}")


if __name__ == "__main__":
    main()
