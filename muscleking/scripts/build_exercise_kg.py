"""
Compatibility wrapper for the exercise knowledge-graph tests.

The ingestion implementation lives in exercise_db_ingest.py. Older tests import
ExerciseKGBuilder from build_exercise_kg, so this module keeps that public name
available and exposes the small helper surface those tests exercise.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from exercise_db_ingest import ExerciseDBIngester


class ExerciseKGBuilder(ExerciseDBIngester):
    """Small test-friendly facade over ExerciseDBIngester."""

    def __init__(self, neo4j_graph=None, limit: Optional[int] = None, batch_size: int = 50):
        super().__init__(neo4j_graph=neo4j_graph, limit=limit, batch_size=batch_size)

    def _estimate_difficulty(self, exercise: Dict[str, Any], name: Optional[str] = None) -> str:
        exercise_name = (name or exercise.get("name", "")).lower()
        difficult_keywords = ["爆发", "爆发力", "奥林匹克", "挺举", "抓举", "硬拉", "深蹲", "卧推"]
        easy_keywords = ["拉伸", "热身", "放松", "收缩", "激活", "弯举", "平板支撑"]
        if any(keyword in exercise_name for keyword in difficult_keywords):
            return "hard"
        if any(keyword in exercise_name for keyword in easy_keywords):
            return "easy"
        return "medium"

    def _estimate_goals(self, exercise_or_name: Any) -> List[str]:
        name = (
            exercise_or_name.get("name", "")
            if isinstance(exercise_or_name, dict)
            else str(exercise_or_name)
        ).lower()
        goals = ["增肌", "力量"]
        if any(keyword in name for keyword in ["跑步", "跳绳", "登山", "跳跃", "波比"]):
            goals.extend(["减脂", "心肺"])
        if any(keyword in name for keyword in ["平板", "卷腹", "桥", "死虫", "俄罗斯转体"]):
            goals.append("核心")
        return list(dict.fromkeys(goals))

    def _build_cypher(
        self,
        *,
        exercise_id: str,
        name: str,
        description: str,
        equipment: List[str],
        muscles: List[str],
        instructions: List[str],
        difficulty: str,
        goals: List[str],
    ) -> str:
        lines = [
            "MERGE (e:Exercise {id: $exercise_id})",
            "SET e.name = $name, e.description = $description",
        ]
        lines.extend("MERGE (e)-[:USES_EQUIPMENT]->(:Equipment {name: $equipment})" for _ in equipment)
        lines.extend("MERGE (e)-[:TARGETS_MUSCLE]->(:Muscle {name: $muscle})" for _ in muscles)
        lines.append("MERGE (e)-[:HAS_DIFFICULTY]->(:Difficulty {name: $difficulty})")
        lines.extend("MERGE (e)-[:SUPPORTS_GOAL]->(:TrainingGoal {name: $goal})" for _ in goals)
        lines.extend("MERGE (e)-[:HAS_STEP]->(:ExerciseStep {instruction: $instruction})" for _ in instructions)
        return "\n".join(lines)

    def get_demo_exercises(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": "demo_squat",
                "name": "杠铃深蹲",
                "equipment": ["barbell"],
                "targetMuscle": ["quadriceps", "glutes"],
                "secondaryMuscles": ["hamstrings", "core"],
                "instructions": ["双脚与肩同宽站立", "屈髋屈膝下蹲", "发力站起回到起始位置"],
            },
            {
                "id": "demo_pushup",
                "name": "俯卧撑",
                "equipment": ["body weight"],
                "targetMuscle": ["chest", "triceps"],
                "secondaryMuscles": ["deltoids", "core"],
                "instructions": ["双手撑地", "身体保持直线下降", "推起回到起始位置"],
            },
        ]

    async def clear_existing_data(self) -> None:
        if self.neo4j_graph is not None:
            self.neo4j_graph.query("MATCH (n) DETACH DELETE n")

    async def build_kg(self, exercises: List[Dict[str, Any]]) -> None:
        parsed = [self.parse_exercise(exercise) for exercise in exercises]
        await self.import_to_neo4j(parsed)

    def verify_graph(self) -> Dict[str, int]:
        if self.neo4j_graph is None:
            return {"exercises": 0, "relationships": 0, "muscles": 0, "equipment": 0}
        queries = {
            "exercises": "MATCH (e:Exercise) RETURN count(e) AS count",
            "relationships": "MATCH ()-[r]->() RETURN count(r) AS count",
            "muscles": "MATCH (m:Muscle) RETURN count(m) AS count",
            "equipment": "MATCH (e:Equipment) RETURN count(e) AS count",
        }
        stats: Dict[str, int] = {}
        for key, query in queries.items():
            result = self.neo4j_graph.query(query)
            stats[key] = int(result[0]["count"]) if result else 0
        return stats
