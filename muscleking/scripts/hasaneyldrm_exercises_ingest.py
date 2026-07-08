"""
Import hasaneyldrm/exercises-dataset into the MuscleKing graph and vector KB.

Data source:
    https://github.com/hasaneyldrm/exercises-dataset

Usage:
    python muscleking/scripts/hasaneyldrm_exercises_ingest.py --limit 20 --clear-graph
    python muscleking/scripts/hasaneyldrm_exercises_ingest.py --clear-graph --clear-vector --with-vector
    python muscleking/scripts/hasaneyldrm_exercises_ingest.py --local-file /path/to/exercises.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import aiohttp
from loguru import logger

scripts_dir = Path(__file__).resolve().parent
scripts_parent = scripts_dir.parent
project_root = scripts_parent.parent

sys.path.insert(0, str(project_root))
sys.path.insert(0, str(scripts_parent))

DATASET_URL = (
    "https://raw.githubusercontent.com/hasaneyldrm/exercises-dataset/"
    "main/data/exercises.json"
)
DATASET_SOURCE = "hasaneyldrm/exercises-dataset"
DATASET_REPO_URL = "https://github.com/hasaneyldrm/exercises-dataset"


class HasaneyldrmExercisesIngester:
    """Importer for hasaneyldrm/exercises-dataset."""

    def __init__(
        self,
        neo4j_graph,
        *,
        limit: Optional[int] = None,
        batch_size: int = 50,
        language: str = "zh",
    ) -> None:
        self.neo4j_graph = neo4j_graph
        self.limit = limit
        self.batch_size = batch_size
        self.language = language

    async def fetch_exercises(self, local_file: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Load exercises from a local JSON file or the upstream GitHub raw URL."""
        if local_file:
            logger.info("从本地文件读取动作数据: {}", local_file)
            data = json.loads(local_file.read_text(encoding="utf-8"))
        else:
            logger.info("从 {} 获取动作数据...", DATASET_SOURCE)
            timeout = aiohttp.ClientTimeout(total=60)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(DATASET_URL) as response:
                    if response.status != 200:
                        raise RuntimeError(f"数据集请求失败: HTTP {response.status}")
                    data = await response.json()

        if isinstance(data, dict):
            exercises = data.get("exercises") or data.get("data") or []
        else:
            exercises = data

        if not isinstance(exercises, list):
            raise ValueError("数据集格式错误: 期望 JSON list 或包含 exercises/data 的 object")

        if self.limit:
            exercises = exercises[: self.limit]

        logger.info("读取到 {} 个动作", len(exercises))
        return exercises

    def parse_exercise(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize one upstream exercise into MuscleKing's canonical shape."""
        raw_id = str(raw.get("id") or raw.get("exerciseId") or raw.get("name") or "").strip()
        name = str(raw.get("name") or raw_id).strip()
        source_id = raw_id or self._slug(name)
        exercise_id = f"hasaneyldrm:{source_id}"

        description = self._localized_text(raw.get("instructions"))
        instructions = self._localized_steps(raw.get("instruction_steps"))
        if not instructions and description:
            instructions = self._sentence_split(description)

        body_part = self._clean(raw.get("body_part") or raw.get("bodyPart") or raw.get("category"))
        category = self._clean(raw.get("category") or body_part)
        equipment = self._clean(raw.get("equipment") or raw.get("equipments"))
        target = self._clean(raw.get("target") or raw.get("muscle_group") or raw.get("primaryMuscles"))
        secondary = self._clean_list(raw.get("secondary_muscles") or raw.get("secondaryMuscles"))

        target_muscles = self._dedupe([target] if target else [])
        all_muscles = self._dedupe(target_muscles + secondary)

        return {
            "id": exercise_id,
            "source": DATASET_SOURCE,
            "source_id": source_id,
            "source_url": DATASET_REPO_URL,
            "name": name,
            "description": description,
            "category": category,
            "body_part": body_part,
            "equipment": equipment,
            "target_muscles": target_muscles,
            "secondary_muscles": secondary,
            "all_muscles": all_muscles,
            "instructions": instructions,
            "difficulty": self._estimate_difficulty(raw),
            "goals": self._estimate_goals(raw),
            "media_id": self._clean(raw.get("media_id")),
            "image": self._clean(raw.get("image")),
            "gif_url": self._media_url(raw),
            "created_at": self._clean(raw.get("created_at")),
            "raw": raw,
        }

    async def clear_graph(self) -> None:
        """Delete the current graph database contents."""
        logger.warning("清空 Neo4j 当前数据库中的全部节点和关系...")
        self.neo4j_graph.query("MATCH (n) DETACH DELETE n")
        logger.info("Neo4j 清空完成")

    async def create_constraints(self) -> None:
        """Create constraints used by the importer."""
        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS exercise_id FOR (e:Exercise) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS muscle_name FOR (m:Muscle) REQUIRE m.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS equipment_name FOR (e:Equipment) REQUIRE e.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS category_name FOR (c:Category) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS difficulty_name FOR (d:Difficulty) REQUIRE d.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS goal_name FOR (g:TrainingGoal) REQUIRE g.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS step_id FOR (s:ExerciseStep) REQUIRE s.id IS UNIQUE",
        ]
        legacy_constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS exercise_id ON (e:Exercise) ASSERT e.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS muscle_name ON (m:Muscle) ASSERT m.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS equipment_name ON (e:Equipment) ASSERT e.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS category_name ON (c:Category) ASSERT c.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS difficulty_name ON (d:Difficulty) ASSERT d.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS goal_name ON (g:TrainingGoal) ASSERT g.name IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS step_id ON (s:ExerciseStep) ASSERT s.id IS UNIQUE",
        ]

        for current, legacy in zip(constraints, legacy_constraints):
            try:
                self.neo4j_graph.query(current)
            except Exception:
                try:
                    self.neo4j_graph.query(legacy)
                except Exception as exc:
                    logger.debug("创建约束失败，可能已存在: {}", exc)

    async def import_to_graph(self, raw_exercises: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Import normalized exercises into Neo4j and return the normalized records."""
        await self.create_constraints()

        normalized = [self.parse_exercise(raw) for raw in raw_exercises]
        total = len(normalized)

        for index, exercise in enumerate(normalized, start=1):
            self._upsert_exercise(exercise)
            if index % self.batch_size == 0 or index == total:
                logger.info("Graph 导入进度: {}/{}", index, total)

        logger.info("Graph 导入完成，共处理 {} 个动作", total)
        return normalized

    async def rebuild_vector_kb(
        self,
        exercises: List[Dict[str, Any]],
        *,
        clear_vector: bool = False,
    ) -> Dict[str, int]:
        """Optionally clear and rebuild the Milvus vector KB from normalized exercises."""
        from muscleking.app.services.knowledge_base_service import KnowledgeBaseService

        service = KnowledgeBaseService()
        try:
            if clear_vector:
                logger.warning("清空 Milvus 向量集合...")
                await service.clear()

            success = 0
            error = 0
            chunk_count = 0
            for start in range(0, len(exercises), self.batch_size):
                batch = exercises[start : start + self.batch_size]
                documents = []

                for exercise in batch:
                    vector_doc = self.to_vector_document(exercise)
                    content = service._format_exercise_content(vector_doc)
                    metadata = {
                        "exercise_id": exercise["id"],
                        "name": exercise["name"],
                        "source": exercise.get("source"),
                        "source_id": exercise.get("source_id"),
                    }
                    if not content.strip():
                        error += 1
                        continue
                    documents.extend(service._split_into_documents(content, metadata))

                if not documents:
                    logger.info("向量库导入进度: {}/{}", min(start + len(batch), len(exercises)), len(exercises))
                    continue

                embeddings = await asyncio.to_thread(
                    service.embeddings.embed_documents,
                    [doc.page_content for doc in documents],
                )
                result = await asyncio.to_thread(service._store_documents, documents, embeddings)
                if result.get("stored"):
                    success += len(batch)
                    chunk_count += int(result.get("add_count", 0))
                else:
                    error += len(batch)

                logger.info("向量库导入进度: {}/{}", min(start + len(batch), len(exercises)), len(exercises))

            return {"success": success, "error": error, "total": len(exercises), "chunks": chunk_count}
        finally:
            await service.close()

    def to_vector_document(self, exercise: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a normalized exercise to KnowledgeBaseService.add_exercise input."""
        return {
            "id": exercise["id"],
            "name": exercise["name"],
            "equipments": [exercise["equipment"]] if exercise.get("equipment") else [],
            "bodyParts": [exercise["body_part"]] if exercise.get("body_part") else [],
            "targetMuscles": exercise.get("target_muscles", []),
            "secondaryMuscles": exercise.get("secondary_muscles", []),
            "exerciseType": [exercise["category"]] if exercise.get("category") else [],
            "overview": [exercise.get("description", "")],
            "instructions": exercise.get("instructions", []),
            "source": exercise.get("source"),
            "source_id": exercise.get("source_id"),
            "source_url": exercise.get("source_url"),
        }

    def verify_graph(self) -> Dict[str, int]:
        """Return basic Neo4j counts after import."""
        queries = {
            "exercises": "MATCH (e:Exercise) RETURN count(e) AS count",
            "muscles": "MATCH (m:Muscle) RETURN count(m) AS count",
            "equipment": "MATCH (e:Equipment) RETURN count(e) AS count",
            "categories": "MATCH (c:Category) RETURN count(c) AS count",
            "steps": "MATCH (s:ExerciseStep) RETURN count(s) AS count",
            "relationships": "MATCH ()-[r]->() RETURN count(r) AS count",
        }
        stats: Dict[str, int] = {}
        for key, query in queries.items():
            result = self.neo4j_graph.query(query)
            stats[key] = int(result[0]["count"]) if result else 0
        return stats

    def _upsert_exercise(self, exercise: Dict[str, Any]) -> None:
        cypher = """
        MERGE (e:Exercise {id: $id})
        SET e.name = $name,
            e.description = $description,
            e.source = $source,
            e.source_id = $source_id,
            e.source_url = $source_url,
            e.body_part = $body_part,
            e.category = $category,
            e.media_id = $media_id,
            e.image = $image,
            e.gif_url = $gif_url,
            e.source_created_at = $created_at
        """
        self.neo4j_graph.query(cypher, params=self._exercise_params(exercise))

        if exercise.get("category"):
            self.neo4j_graph.query(
                """
                MATCH (e:Exercise {id: $id})
                MERGE (c:Category {name: $category})
                MERGE (e)-[:BELONGS_TO_CATEGORY]->(c)
                """,
                params=self._exercise_params(exercise),
            )

        if exercise.get("equipment"):
            self.neo4j_graph.query(
                """
                MATCH (e:Exercise {id: $id})
                MERGE (eq:Equipment {name: $equipment})
                MERGE (e)-[:USES_EQUIPMENT]->(eq)
                """,
                params=self._exercise_params(exercise),
            )

        for muscle in exercise.get("target_muscles", []):
            self.neo4j_graph.query(
                """
                MATCH (e:Exercise {id: $id})
                MERGE (m:Muscle {name: $muscle})
                MERGE (e)-[:TARGETS_MUSCLE {is_main: true}]->(m)
                """,
                params={**self._exercise_params(exercise), "muscle": muscle},
            )

        for muscle in exercise.get("secondary_muscles", []):
            self.neo4j_graph.query(
                """
                MATCH (e:Exercise {id: $id})
                MERGE (m:Muscle {name: $muscle})
                MERGE (e)-[:TARGETS_MUSCLE {is_main: false}]->(m)
                """,
                params={**self._exercise_params(exercise), "muscle": muscle},
            )

        self.neo4j_graph.query(
            """
            MATCH (e:Exercise {id: $id})
            MERGE (d:Difficulty {name: $difficulty})
            MERGE (e)-[:HAS_DIFFICULTY]->(d)
            """,
            params=self._exercise_params(exercise),
        )

        for goal in exercise.get("goals", []):
            self.neo4j_graph.query(
                """
                MATCH (e:Exercise {id: $id})
                MERGE (g:TrainingGoal {name: $goal})
                MERGE (e)-[:SUPPORTS_GOAL]->(g)
                """,
                params={**self._exercise_params(exercise), "goal": goal},
            )

        for order, instruction in enumerate(exercise.get("instructions", []), start=1):
            self.neo4j_graph.query(
                """
                MATCH (e:Exercise {id: $id})
                MERGE (s:ExerciseStep {id: $step_id})
                SET s.order = $order,
                    s.instruction = $instruction
                MERGE (e)-[:HAS_STEP {order: $order}]->(s)
                """,
                params={
                    **self._exercise_params(exercise),
                    "step_id": f"{exercise['id']}:step:{order}",
                    "order": order,
                    "instruction": instruction,
                },
            )

    def _exercise_params(self, exercise: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": exercise["id"],
            "name": exercise["name"],
            "description": exercise.get("description", ""),
            "source": exercise.get("source", DATASET_SOURCE),
            "source_id": exercise.get("source_id", ""),
            "source_url": exercise.get("source_url", DATASET_REPO_URL),
            "body_part": exercise.get("body_part", ""),
            "category": exercise.get("category", ""),
            "equipment": exercise.get("equipment", ""),
            "difficulty": exercise.get("difficulty", "medium"),
            "media_id": exercise.get("media_id", ""),
            "image": exercise.get("image", ""),
            "gif_url": exercise.get("gif_url", ""),
            "created_at": exercise.get("created_at", ""),
        }

    def _localized_text(self, value: Any) -> str:
        if isinstance(value, dict):
            return str(value.get(self.language) or value.get("zh") or value.get("en") or "").strip()
        if isinstance(value, list):
            return " ".join(str(item).strip() for item in value if str(item).strip())
        if value is None:
            return ""
        return str(value).strip()

    def _localized_steps(self, value: Any) -> List[str]:
        if isinstance(value, dict):
            selected = value.get(self.language) or value.get("zh") or value.get("en") or []
            return self._clean_list(selected)
        return self._clean_list(value)

    def _estimate_difficulty(self, raw: Dict[str, Any]) -> str:
        level = self._clean(raw.get("level") or raw.get("difficulty")).lower()
        if level in {"beginner", "easy", "初级"}:
            return "easy"
        if level in {"expert", "advanced", "hard", "困难", "高级"}:
            return "hard"

        name = self._clean(raw.get("name")).lower()
        difficult_keywords = ["snatch", "clean", "jerk", "muscle-up", "pistol", "爆发", "挺举", "抓举"]
        easy_keywords = ["stretch", "warm", "raise", "curl", "拉伸", "热身"]
        if any(keyword in name for keyword in difficult_keywords):
            return "hard"
        if any(keyword in name for keyword in easy_keywords):
            return "easy"
        return "medium"

    def _estimate_goals(self, raw: Dict[str, Any]) -> List[str]:
        text = " ".join(
            self._clean(raw.get(key)).lower()
            for key in ["name", "category", "body_part", "target", "equipment"]
        )
        goals = ["增肌", "力量"]
        if any(keyword in text for keyword in ["cardio", "run", "jump", "burpee", "aerobic"]):
            goals.extend(["减脂", "心肺"])
        if any(keyword in text for keyword in ["waist", "abs", "core"]):
            goals.append("核心")
        return self._dedupe(goals)

    def _media_url(self, raw: Dict[str, Any]) -> str:
        explicit = self._clean(raw.get("gif_url") or raw.get("gifUrl"))
        if explicit:
            return explicit
        media_id = self._clean(raw.get("media_id"))
        if not media_id:
            return ""
        return f"https://static.exercisedb.dev/media/{media_id}.gif"

    def _clean(self, value: Any) -> str:
        if isinstance(value, list):
            return self._clean(value[0]) if value else ""
        if value is None:
            return ""
        return str(value).strip()

    def _clean_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return self._dedupe(str(item).strip() for item in value if str(item).strip())
        text = str(value).strip()
        return [text] if text else []

    def _sentence_split(self, text: str) -> List[str]:
        return [part.strip() for part in text.replace("。", ".").split(".") if part.strip()]

    def _dedupe(self, values: Iterable[str]) -> List[str]:
        seen: Dict[str, None] = {}
        for value in values:
            cleaned = str(value).strip()
            if cleaned:
                seen.setdefault(cleaned, None)
        return list(seen.keys())

    def _slug(self, value: str) -> str:
        return "-".join(value.lower().strip().split())


async def main() -> None:
    parser = argparse.ArgumentParser(description="导入 hasaneyldrm/exercises-dataset 到 MuscleKing")
    parser.add_argument("--local-file", type=Path, default=None, help="使用本地 exercises.json")
    parser.add_argument("--limit", type=int, default=None, help="限制导入动作数量")
    parser.add_argument("--batch-size", type=int, default=50, help="批量进度日志间隔")
    parser.add_argument("--language", default="zh", help="优先使用的说明语言，默认 zh")
    parser.add_argument("--clear-graph", action="store_true", help="导入前清空 Neo4j 当前数据库")
    parser.add_argument("--skip-graph", action="store_true", help="跳过 Neo4j 写入，仅解析数据供向量库使用")
    parser.add_argument("--with-vector", action="store_true", help="同步重建 Milvus 向量知识库")
    parser.add_argument("--clear-vector", action="store_true", help="导入向量前清空 Milvus collection")
    parser.add_argument("--verify", action="store_true", help="导入后输出图谱统计")
    args = parser.parse_args()

    logger.remove()
    logger.add(sys.stdout, level="INFO", format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>")

    if args.clear_graph and args.skip_graph:
        raise SystemExit("--clear-graph 不能和 --skip-graph 同时使用")

    graph = None
    if not args.skip_graph:
        from muscleking.app.persistence.core.neo4jconn import get_neo4j_graph

        graph = get_neo4j_graph()
    ingester = HasaneyldrmExercisesIngester(
        graph,
        limit=args.limit,
        batch_size=args.batch_size,
        language=args.language,
    )

    if args.clear_graph:
        await ingester.clear_graph()

    raw_exercises = await ingester.fetch_exercises(args.local_file)
    if args.skip_graph:
        normalized = [ingester.parse_exercise(raw) for raw in raw_exercises]
        logger.info("已跳过 Graph 写入，仅解析 {} 个动作", len(normalized))
    else:
        normalized = await ingester.import_to_graph(raw_exercises)

    if args.with_vector:
        stats = await ingester.rebuild_vector_kb(normalized, clear_vector=args.clear_vector)
        logger.info("向量库导入统计: {}", stats)
    elif args.clear_vector:
        raise SystemExit("--clear-vector 需要同时指定 --with-vector")

    if args.verify and not args.skip_graph:
        logger.info("Graph 统计: {}", ingester.verify_graph())


if __name__ == "__main__":
    asyncio.run(main())
