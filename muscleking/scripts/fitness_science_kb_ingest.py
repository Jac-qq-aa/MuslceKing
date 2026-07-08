"""
Rebuild the Milvus KB with fitness science documents.

Usage:
    python muscleking/scripts/fitness_science_kb_ingest.py --clear-vector
    python muscleking/scripts/fitness_science_kb_ingest.py --file path/to/docs.jsonl --clear-vector
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from loguru import logger

scripts_dir = Path(__file__).resolve().parent
scripts_parent = scripts_dir.parent
project_root = scripts_parent.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(scripts_parent))

DEFAULT_DOCS = project_root / "muscleking" / "data" / "fitness_science_kb_zh.jsonl"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} is not valid JSON") from exc
        if not doc.get("id") or not doc.get("title") or not doc.get("content"):
            raise ValueError(f"{path}:{line_no} requires id, title and content")
        docs.append(doc)
    return docs


def format_document(doc: Dict[str, Any]) -> str:
    parts = [
        f"标题：{doc['title']}",
        f"分类：{doc.get('category', '')}",
        f"来源：{doc.get('source', '')}",
        "",
        str(doc["content"]).strip(),
    ]
    return "\n".join(part for part in parts if part is not None).strip()


async def main() -> None:
    parser = argparse.ArgumentParser(description="导入健身科普文档到 Milvus KB")
    parser.add_argument("--file", type=Path, default=DEFAULT_DOCS, help="JSONL 文档路径")
    parser.add_argument("--clear-vector", action="store_true", help="导入前清空 Milvus collection")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>")

    from muscleking.app.services.knowledge_base_service import KnowledgeBaseService

    docs = load_jsonl(args.file)
    service = KnowledgeBaseService()
    try:
        if args.clear_vector:
            logger.warning("清空 Milvus 向量集合，准备用健身科普文档重建 KB...")
            await service.clear()

        success = 0
        error = 0
        for doc in docs:
            metadata = {
                "exercise_id": doc["id"],
                "name": doc["title"],
                "title": doc["title"],
                "source": doc.get("source", ""),
                "category": doc.get("category", ""),
            }
            result = await service.ingest_text(format_document(doc), metadata=metadata)
            if result.get("add_count", 0) > 0:
                success += 1
            else:
                error += 1
            logger.info("导入文档: {} chunks={}", doc["title"], result.get("add_count", 0))

        stats = await service.get_stats()
        logger.info("导入完成: success={} error={} total={} stats={}", success, error, len(docs), stats)
    finally:
        await service.close()


if __name__ == "__main__":
    asyncio.run(main())
