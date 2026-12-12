"""Phase 3: Build FAISS/Numpy dense index and BM25 lexical index under data/index/."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from rag.common import REPO_ROOT, iter_jsonl, load_yaml


def tokenize_lexical(text: str) -> list[str]:
    """Tokenize text preserving Sanskrit/English terms for BM25 exact matching."""
    return re.findall(r"[a-z0-9\u0900-\u097f]+", text.lower())


class SimpleBM25:
    """Lightweight, serializable BM25Okapi implementation with zero mandatory external deps."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_freqs: list[dict[str, int]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in tokenized_docs:
            counts = Counter(doc)
            self.doc_freqs.append(dict(counts))
            self.doc_lens.append(len(doc))
            df.update(counts.keys())

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs or not query_tokens:
            return scores
        for qt in query_tokens:
            idf = self.idf.get(qt)
            if idf is None:
                continue
            for idx, tf_map in enumerate(self.doc_freqs):
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "n_docs": self.n_docs,
            "doc_freqs": self.doc_freqs,
            "doc_lens": self.doc_lens,
            "avgdl": self.avgdl,
            "idf": self.idf,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SimpleBM25":
        obj = cls([], k1=payload["k1"], b=payload["b"])
        obj.n_docs = payload["n_docs"]
        obj.doc_freqs = payload["doc_freqs"]
        obj.doc_lens = payload["doc_lens"]
        obj.avgdl = payload["avgdl"]
        obj.idf = payload["idf"]
        return obj


def build_indexes(config_path: str = "configs/rag.yaml", backend: str = "auto") -> dict[str, Any]:
    """Build dense vector index + BM25 index + parent lookup map."""
    cfg = load_yaml(config_path)
    index_dir = REPO_ROOT / cfg["paths"]["index_dir"]
    parents_dir = REPO_ROOT / cfg["paths"]["parents_dir"]

    records_path = index_dir / "corpus_records.jsonl"
    emb_path = index_dir / "embeddings.npy"
    if not records_path.exists() or not emb_path.exists():
        raise SystemExit("Missing embeddings/records. Run `python -m rag.embed` first.")

    records = list(iter_jsonl(records_path))
    embeddings = np.load(emb_path).astype(np.float32)

    vector_backend = "numpy"
    if backend in ("auto", "faiss"):
        try:
            import faiss  # type: ignore

            dim = embeddings.shape[1]
            idx = faiss.IndexFlatIP(dim)
            idx.add(embeddings)
            faiss.write_index(idx, str(index_dir / "faiss.index"))
            vector_backend = "faiss"
        except ImportError:
            if backend == "faiss":
                raise
            vector_backend = "numpy"

    tokenized = [tokenize_lexical(f"{r.get('work','')} {r.get('section','')} {' '.join(r.get('entities', []))} {r['text']}") for r in records]
    bm25 = SimpleBM25(tokenized)
    (index_dir / "bm25.json").write_text(json.dumps(bm25.to_dict(), ensure_ascii=False), encoding="utf-8")

    # Persist compact parent index for fast context expansion
    parents_map: dict[str, dict[str, Any]] = {}
    if parents_dir.exists():
        for pf in sorted(parents_dir.glob("*.jsonl")):
            for p in iter_jsonl(pf):
                parents_map[p["parent_id"]] = {
                    "parent_id": p["parent_id"],
                    "work": p["work"],
                    "section": p["section"],
                    "chapter": p["chapter"],
                    "page_start": p["page_start"],
                    "page_end": p["page_end"],
                    "text": p["text"],
                }
    with open(index_dir / "parents_map.pkl", "wb") as fh:
        pickle.dump(parents_map, fh)

    manifest = {
        "vector_backend": vector_backend,
        "bm25_backend": "SimpleBM25",
        "num_records": len(records),
        "num_parents": len(parents_map),
        "level_counts": dict(Counter(r.get("level", "chunk") for r in records)),
    }
    (index_dir / "index_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--backend", choices=["auto", "faiss", "numpy"], default="auto")
    args = parser.parse_args()
    manifest = build_indexes(args.config, backend=args.backend)
    print(f"Index built: {manifest}")


if __name__ == "__main__":
    main()
