"""Phase 3: Hybrid vector + BM25 retrieval with Reciprocal Rank Fusion, alias expansion, and entity cards."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from rag.common import (
    REPO_ROOT,
    decompose_broad_query,
    detect_query_language,
    expand_query_with_aliases,
    iter_jsonl,
    load_json,
    load_yaml,
    normalize_query_for_retrieval,
)
from rag.embed import hash_embed_texts, st_embed_texts
from rag.index import SimpleBM25, tokenize_lexical


def rrf_merge(
    ranked_lists: list[list[tuple[str, float]]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked (doc_id, score) lists using Reciprocal Rank Fusion."""
    fused: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank_idx, (doc_id, _) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank_idx)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    """Hybrid Dense + BM25 + RRF retriever with entity-card & parent-chapter expansion."""

    def __init__(self, config_path: str = "configs/rag.yaml") -> None:
        self.cfg = load_yaml(config_path)
        paths = self.cfg["paths"]
        self.ret_cfg = self.cfg["retrieval"]
        self.emb_cfg = self.cfg["embedding"]
        self.index_dir = REPO_ROOT / paths["index_dir"]
        self.aliases_map = load_json(paths["aliases_file"])

        self.records: list[dict[str, Any]] = list(iter_jsonl(self.index_dir / "corpus_records.jsonl"))
        self.by_id: dict[str, dict[str, Any]] = {r["record_id"]: r for r in self.records}
        self.id_list: list[str] = [r["record_id"] for r in self.records]
        self.entity_cards: dict[str, dict[str, Any]] = {
            r["entity"]: r for r in self.records if r.get("level") == "entity"
        }

        embed_meta_path = self.index_dir / "embed_meta.json"
        self.embed_meta = json.loads(embed_meta_path.read_text(encoding="utf-8")) if embed_meta_path.exists() else {"backend": "hash"}

        self.embeddings = np.load(self.index_dir / "embeddings.npy").astype(np.float32)
        faiss_path = self.index_dir / "faiss.index"
        self.faiss_index = None
        if faiss_path.exists():
            try:
                import faiss  # type: ignore
                self.faiss_index = faiss.read_index(str(faiss_path))
            except ImportError:
                self.faiss_index = None

        bm25_json = self.index_dir / "bm25.json"
        if bm25_json.exists():
            self.bm25 = SimpleBM25.from_dict(json.loads(bm25_json.read_text(encoding="utf-8")))
        else:
            with open(self.index_dir / "bm25.pkl", "rb") as fh:
                self.bm25 = pickle.load(fh)

        parents_pkl = self.index_dir / "parents_map.pkl"
        self.parents_map: dict[str, dict[str, Any]] = {}
        if parents_pkl.exists():
            with open(parents_pkl, "rb") as fh:
                self.parents_map = pickle.load(fh)

    def _encode_query(self, query: str) -> np.ndarray:
        if self.embed_meta.get("backend") == "st":
            return st_embed_texts([query], model_name=self.emb_cfg["model_name"], batch_size=1, fp16=bool(self.emb_cfg.get("fp16", True)))
        return hash_embed_texts([query], dim=int(self.embeddings.shape[1]))

    def _dense_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q_vec = self._encode_query(query)
        k = min(top_k, len(self.id_list))
        if self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q_vec, k)
            return [(self.id_list[int(i)], float(s)) for i, s in zip(indices[0], scores[0]) if int(i) >= 0]
        sims = (self.embeddings @ q_vec[0]).astype(np.float32)
        top_idx = np.argsort(-sims)[:k]
        return [(self.id_list[int(i)], float(sims[int(i)])) for i in top_idx]

    def _bm25_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q_toks = tokenize_lexical(query)
        scores = self.bm25.get_scores(q_toks)
        k = min(top_k, len(self.id_list))
        top_idx = np.argsort(-scores)[:k]
        return [(self.id_list[int(i)], float(scores[int(i)])) for i in top_idx if float(scores[int(i)]) > 0]

    def retrieve(self, query: str, top_k: int = 10, lang: str | None = None) -> dict[str, Any]:
        """Run hybrid retrieval with alias expansion, query decomposition, RRF, and entity cards."""
        detected_lang = lang or detect_query_language(query)
        norm_query = normalize_query_for_retrieval(query, detected_lang)
        entities, expanded_query = expand_query_with_aliases(norm_query, self.aliases_map) if self.ret_cfg.get("expand_aliases", True) else ([], norm_query)
        sub_queries = decompose_broad_query(expanded_query, entities)

        vec_k = int(self.ret_cfg.get("vector_top_k", 30))
        bm_k = int(self.ret_cfg.get("bm25_top_k", 30))
        rrf_k = int(self.ret_cfg.get("rrf_k", 60))

        ranked_lists: list[list[tuple[str, float]]] = []
        for sq in sub_queries:
            ranked_lists.append(self._dense_search(sq, vec_k))
            ranked_lists.append(self._bm25_search(sq, bm_k))

        fused = rrf_merge(ranked_lists, rrf_k=rrf_k)
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # Include entity cards first when broad query or entity detected
        if self.ret_cfg.get("include_entity_card", True):
            for ent in entities:
                card = self.entity_cards.get(ent)
                if card and card["record_id"] not in seen_ids:
                    rec = dict(card)
                    rec["rrf_score"] = 1.0
                    results.append(rec)
                    seen_ids.add(card["record_id"])
                    # Also pull up to 2 direct linked original chunks for verifiable quoting
                    for cid in card.get("chunk_ids", [])[:2]:
                        if cid in self.by_id and cid not in seen_ids:
                            linked = dict(self.by_id[cid])
                            linked["rrf_score"] = 0.5
                            results.append(linked)
                            seen_ids.add(cid)

        for doc_id, score in fused:
            if doc_id in seen_ids or doc_id not in self.by_id:
                continue
            rec = dict(self.by_id[doc_id])
            rec["rrf_score"] = float(score)
            results.append(rec)
            seen_ids.add(doc_id)
            if len(results) >= max(top_k * 2, 20):
                break

        # Ensure summary provenance chunks are resolved so verify.py always checks original chunks
        resolved_chunks: list[dict[str, Any]] = []
        chunk_seen: set[str] = set()
        for r in results:
            if r.get("level") == "chunk":
                if r["record_id"] not in chunk_seen:
                    resolved_chunks.append(r)
                    chunk_seen.add(r["record_id"])
            else:
                for cid in r.get("chunk_ids", [])[:3]:
                    if cid in self.by_id and cid not in chunk_seen:
                        linked = dict(self.by_id[cid])
                        linked["rrf_score"] = r.get("rrf_score", 0.0) * 0.9
                        resolved_chunks.append(linked)
                        chunk_seen.add(cid)

        return {
            "query": query,
            "language": detected_lang,
            "normalized_query": norm_query,
            "expanded_query": expanded_query,
            "sub_queries": sub_queries,
            "entities": entities,
            "candidates": results[: max(top_k * 2, 20)],
            "chunks": resolved_chunks[: max(top_k * 2, 20)],
            "parents_map": self.parents_map,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    retriever = HybridRetriever(args.config)
    out = retriever.retrieve(args.query, top_k=args.top_k)
    print(f"Entities={out['entities']} SubQueries={len(out['sub_queries'])} Chunks={len(out['chunks'])}")
    for idx, ch in enumerate(out["chunks"][: args.top_k], start=1):
        print(f"[{idx}] {ch['chunk_id']} ({ch['work']}, {ch['section']}, ch.{ch['chapter']}) rrf={ch.get('rrf_score', 0):.4f}")
        print("   ", ch["text"][:140])


if __name__ == "__main__":
    main()
