"""JSON-backed vector store for chunks and embeddings."""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import EMBEDDING_MODEL, KNOWLEDGE_BASE_PATH, MANIFEST_PATH


def _ensure_data_dir() -> None:
    KNOWLEDGE_BASE_PATH.parent.mkdir(parents=True, exist_ok=True)


def _empty_kb() -> Dict[str, Any]:
    return {
        "version": 1,
        "embedding_model": EMBEDDING_MODEL,
        "updated_at": None,
        "chunks": [],
    }


def load_knowledge_base() -> Dict[str, Any]:
    _ensure_data_dir()
    if not KNOWLEDGE_BASE_PATH.exists():
        return _empty_kb()
    with KNOWLEDGE_BASE_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def save_knowledge_base(data: Dict[str, Any]) -> None:
    _ensure_data_dir()
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    with KNOWLEDGE_BASE_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_manifest() -> Dict[str, Any]:
    _ensure_data_dir()
    if not MANIFEST_PATH.exists():
        return {"files": {}}
    with MANIFEST_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def save_manifest(data: Dict[str, Any]) -> None:
    _ensure_data_dir()
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def remove_chunks_for_source(kb: Dict[str, Any], source: str) -> None:
    kb["chunks"] = [c for c in kb["chunks"] if c.get("source") != source]


def add_chunks(
    kb: Dict[str, Any],
    *,
    source: str,
    texts: List[str],
    embeddings: List[List[float]],
    pages: List[int],
) -> int:
    for text, embedding, page in zip(texts, embeddings, pages):
        kb["chunks"].append(
            {
                "id": str(uuid.uuid4()),
                "source": source,
                "page": page,
                "text": text,
                "embedding": embedding,
            }
        )
    return len(texts)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def search(kb: Dict[str, Any], query_embedding: List[float], top_k: int = 4) -> List[Dict[str, Any]]:
    scored = []
    for chunk in kb.get("chunks", []):
        score = _cosine_similarity(query_embedding, chunk["embedding"])
        scored.append({**chunk, "score": score})
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def chunk_count(kb: Dict[str, Any]) -> int:
    return len(kb.get("chunks", []))


def list_sources(kb: Dict[str, Any]) -> List[str]:
    return sorted({c["source"] for c in kb.get("chunks", [])})
