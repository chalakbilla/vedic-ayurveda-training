"""Phase 3: Embed structured chunks and summaries into data/index/."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from rag.common import REPO_ROOT, iter_jsonl, load_yaml, write_jsonl


def hash_embed_texts(texts: list[str], dim: int = 384) -> np.ndarray:
    """Deterministic signed feature-hashing dense embeddings (fast CPU test/dev fallback)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        tokens = re.findall(r"[a-z0-9\u0900-\u097f]+", text.lower())
        if not tokens:
            continue
        # Include unigrams + word bigrams for stronger lexical semantics
        feats = list(tokens) + [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        for feat in feats:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest[:4], "little")
            col = val % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            mat[row_idx, col] += sign
        norm = float(np.linalg.norm(mat[row_idx]))
        if norm > 0:
            mat[row_idx] /= norm
    return mat


_ST_MODEL_CACHE: dict[tuple[str, str, bool], Any] = {}


def st_embed_texts(texts: list[str], model_name: str, batch_size: int = 32, fp16: bool = True) -> np.ndarray:
    """Encode texts with cached sentence-transformers embeddings on GPU or CPU."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_key = (model_name, device, bool(fp16 and device == "cuda"))
    model = _ST_MODEL_CACHE.get(cache_key)
    if model is None:
        kwargs: dict[str, Any] = {"trust_remote_code": False}
        if fp16 and device == "cuda":
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        model = SentenceTransformer(model_name, device=device, **kwargs)
        _ST_MODEL_CACHE[cache_key] = model
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 200,
    )
    return np.asarray(emb, dtype=np.float32)


def collect_index_records(cfg: dict[str, Any], max_records: int | None = None) -> list[dict[str, Any]]:
    """Gather child chunks and hierarchical summaries (chapter, parva, entity) into one record list."""
    paths = cfg["paths"]
    records: list[dict[str, Any]] = []

    chunks_root = REPO_ROOT / paths["chunks_dir"]
    for f in sorted(chunks_root.glob("*.jsonl")):
        for rec in iter_jsonl(f):
            out = dict(rec)
            out["record_id"] = rec["chunk_id"]
            out["level"] = "chunk"
            records.append(out)
            if max_records and len(records) >= max_records:
                return records

    summaries_root = REPO_ROOT / paths["summaries_dir"]
    for fname in ("chapter_summaries.jsonl", "parva_summaries.jsonl", "entity_cards.jsonl"):
        spath = summaries_root / fname
        if not spath.exists():
            continue
        for rec in iter_jsonl(spath):
            out = dict(rec)
            out["record_id"] = rec["summary_id"]
            records.append(out)
            if max_records and len(records) >= max_records:
                return records

    return records


def run_embedding(
    config_path: str = "configs/rag.yaml",
    backend: str = "auto",
    max_records: int | None = None,
) -> dict[str, Any]:
    """Compute embeddings for chunks and summaries and persist to data/index/."""
    cfg = load_yaml(config_path)
    emb_cfg = cfg["embedding"]
    index_dir = REPO_ROOT / cfg["paths"]["index_dir"]
    index_dir.mkdir(parents=True, exist_ok=True)

    records = collect_index_records(cfg, max_records=max_records)
    if not records:
        raise SystemExit("No chunks or summaries found. Run ingestion/chunker.py first.")

    texts = [r["text"] for r in records]
    chosen = backend
    if chosen == "auto":
        try:
            import sentence_transformers  # noqa: F401
            chosen = "st"
        except ImportError:
            chosen = "hash"

    if chosen == "st":
        matrix = st_embed_texts(
            texts,
            model_name=emb_cfg["model_name"],
            batch_size=int(emb_cfg.get("batch_size", 32)),
            fp16=bool(emb_cfg.get("fp16", True)),
        )
    else:
        matrix = hash_embed_texts(texts, dim=384)

    np.save(index_dir / "embeddings.npy", matrix)
    write_jsonl(index_dir / "corpus_records.jsonl", records)
    meta = {
        "backend": chosen,
        "model_name": emb_cfg["model_name"] if chosen == "st" else "hash-384",
        "num_records": len(records),
        "dim": int(matrix.shape[1]),
    }
    import json
    (index_dir / "embed_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--backend", choices=["auto", "st", "hash"], default="auto")
    parser.add_argument("--max-records", type=int, default=None)
    args = parser.parse_args()
    meta = run_embedding(args.config, backend=args.backend, max_records=args.max_records)
    print(f"Embedding complete: {meta}")


if __name__ == "__main__":
    main()
