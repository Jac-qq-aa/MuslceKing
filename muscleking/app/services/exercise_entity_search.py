"""Semantic search over exercise entity names and aliases."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

from langchain_community.embeddings import HuggingFaceEmbeddings
from loguru import logger

from muscleking.app.services.vector_store import VectorStore
from muscleking.app.utils.exercise_i18n import compact_exercise_query, normalize_exercise_query
from muscleking.config import settings


@lru_cache(maxsize=1)
def _embeddings() -> HuggingFaceEmbeddings:
    try:
        import torch
    except ModuleNotFoundError:
        torch = None  # type: ignore[assignment]
    device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL_NAME,
        model_kwargs={"device": device, "trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
    )


@lru_cache(maxsize=1)
def _store() -> VectorStore:
    return VectorStore(
        collection_name=settings.EXERCISE_ENTITY_COLLECTION,
        host=settings.MILVUS_HOST,
        port=settings.MILVUS_PORT,
        dimension=settings.EMBEDDING_DIMENSION,
        index_type=settings.MILVUS_INDEX_TYPE,
        metric_type=settings.MILVUS_METRIC_TYPE,
    )


def search_exercise_entities(query: str, *, top_k: int = 5) -> List[Dict[str, Any]]:
    if not query.strip():
        return []
    normalized_query = normalize_exercise_query(query)
    lexical_hits = _lexical_search(normalized_query, top_k=top_k)
    if lexical_hits:
        return lexical_hits
    try:
        embedding = _embeddings().embed_query(normalized_query)
        rows = _store().search(embedding, top_k=top_k)
    except Exception as exc:
        logger.warning("Exercise entity search unavailable: {}", exc)
        return []

    results: List[Dict[str, Any]] = []
    for row in rows:
        metadata = row.get("metadata", {}) or {}
        results.append({
            "exercise_id": metadata.get("exercise_id"),
            "name": metadata.get("name"),
            "source": metadata.get("source"),
            "score": float(row.get("score", 0.0)),
            "content": row.get("content", ""),
        })
    return results


@lru_cache(maxsize=1)
def _entity_rows() -> List[Dict[str, Any]]:
    try:
        return _store().collection.query(
            expr='id != ""',
            output_fields=["id", "content", "exercise_id", "name", "source", "category"],
            limit=5000,
        )
    except Exception as exc:
        logger.warning("Exercise entity lexical cache unavailable: {}", exc)
        return []


def _lexical_search(query: str, *, top_k: int) -> List[Dict[str, Any]]:
    compact = compact_exercise_query(query)
    if len(compact) < 2:
        return []
    hits: List[Dict[str, Any]] = []
    for row in _entity_rows():
        content = row.get("content") or ""
        name = row.get("name") or ""
        aliases = _extract_aliases(content)
        candidates = [name, *aliases]
        score = 0.0
        for candidate in candidates:
            clean_candidate = compact_exercise_query(candidate)
            if not clean_candidate:
                continue
            if compact in clean_candidate or clean_candidate in compact:
                score = max(score, min(len(compact), len(clean_candidate)) / max(len(compact), len(clean_candidate)))
        if score >= 0.45:
            hits.append({
                "exercise_id": row.get("exercise_id"),
                "name": name,
                "source": row.get("source"),
                "score": score + 1.0,
                "content": content,
            })
    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:top_k]


def _extract_aliases(content: str) -> List[str]:
    for line in content.splitlines():
        if line.startswith("别名："):
            return [item.strip() for item in line.removeprefix("别名：").split("，") if item.strip()]
    return []
