"""
Backfill Chinese exercise names and rebuild the exercise entity vector index.

Usage:
    python muscleking/scripts/rebuild_exercise_entities.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List

from loguru import logger

scripts_dir = Path(__file__).resolve().parent
scripts_parent = scripts_dir.parent
project_root = scripts_parent.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(scripts_parent))

from muscleking.app.utils.exercise_i18n import build_exercise_aliases, translate_exercise_name, translate_terms
from muscleking.config import settings


def _entity_text(row: Dict[str, Any], name_zh: str, aliases_zh: List[str]) -> str:
    parts = [
        f"动作中文名：{name_zh}",
        f"动作英文名：{row.get('name', '')}",
        f"别名：{'，'.join(aliases_zh)}",
        f"器械：{translate_terms(row.get('equipment') or '')}",
        f"部位：{translate_terms(row.get('body_part') or '')}",
        f"类型：{translate_terms(row.get('category') or '')}",
    ]
    return "\n".join(part for part in parts if part and not part.endswith("："))


async def main() -> None:
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>")

    from muscleking.app.persistence.core.neo4jconn import get_neo4j_graph
    from muscleking.app.services.knowledge_base_service import KnowledgeBaseService
    from muscleking.app.services.vector_store import VectorStore

    graph = get_neo4j_graph()
    rows = graph.query(
        """
        MATCH (e:Exercise)
        OPTIONAL MATCH (e)-[:USES_EQUIPMENT]->(eq:Equipment)
        RETURN e.id AS id,
               e.name AS name,
               e.body_part AS body_part,
               e.category AS category,
               e.gif_url AS gif_url,
               collect(DISTINCT eq.name) AS equipment
        ORDER BY e.id
        """
    )
    logger.info("读取 Neo4j 动作 {} 条", len(rows))

    vector_store = VectorStore(
        collection_name=settings.EXERCISE_ENTITY_COLLECTION,
        host=settings.MILVUS_HOST,
        port=settings.MILVUS_PORT,
        dimension=settings.EMBEDDING_DIMENSION,
        index_type=settings.MILVUS_INDEX_TYPE,
        metric_type=settings.MILVUS_METRIC_TYPE,
    )
    vector_store.clear_collection()

    kb = KnowledgeBaseService(vector_store=vector_store, chunk_size=2048, chunk_overlap=0)
    try:
        documents: List[str] = []
        ids: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for row in rows:
            name = row.get("name") or ""
            name_zh = translate_exercise_name(name)
            aliases_zh = build_exercise_aliases(name, name_zh)
            graph.query(
                """
                MATCH (e:Exercise {id: $id})
                SET e.name_zh = $name_zh,
                    e.aliases_zh = $aliases_zh
                """,
                params={"id": row["id"], "name_zh": name_zh, "aliases_zh": aliases_zh},
            )
            ids.append(f"entity:{row['id']}")
            documents.append(_entity_text(row, name_zh, aliases_zh))
            metadatas.append({
                "exercise_id": row["id"],
                "name": name_zh,
                "source": row.get("name") or "",
                "category": "exercise_entity",
            })

        batch_size = 64
        total = 0
        for start in range(0, len(documents), batch_size):
            batch_docs = documents[start:start + batch_size]
            embeddings = await asyncio.to_thread(kb.embeddings.embed_documents, batch_docs)
            ok = await asyncio.to_thread(
                vector_store.add_documents,
                ids[start:start + batch_size],
                embeddings,
                batch_docs,
                metadatas[start:start + batch_size],
            )
            if ok:
                total += len(batch_docs)
            logger.info("实体向量导入进度: {}/{}", min(start + batch_size, len(documents)), len(documents))

        logger.info("完成: Neo4j name_zh={} 条, entity vectors={} 条", len(rows), total)
    finally:
        await kb.close()


if __name__ == "__main__":
    asyncio.run(main())
