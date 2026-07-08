from typing import Any, Callable, Coroutine, Dict, List
from pydantic import BaseModel
# 导入必要的模块
from muscleking.app.persistence.core.neo4jconn import get_neo4j_graph
from loguru import logger
from langchain_openai import ChatOpenAI
from muscleking.config import settings
from muscleking.app.agents.retrieve.fitness_retriever import FitnessCypherRetriever
from muscleking.app.agents.cyper_tools.cypher_utils import create_text2cypher_generation_node, create_text2cypher_validation_node, create_text2cypher_execution_node
from muscleking.app.utils.exercise_i18n import normalize_exercise_query, translate_exercise_name, translate_terms



# 获取日志记录器
logger = logger.bind(service="cypher_tools")

# 定义GraphRAG查询的输入状态类型
class CypherQueryInputState(BaseModel):
    task: str
    query: str
    steps: List[str]

# 定义GraphRAG查询的输出状态类型
class CypherQueryOutputState(BaseModel):
    task: str
    query: str
    errors: List[str]
    records: Dict[str, Any]
    steps: List[str]

# 定义GraphRAG API包装器

def create_cypher_query_node(
) -> Callable[
    [CypherQueryInputState],
    Coroutine[Any, Any, Dict[str, List[CypherQueryOutputState] | List[str]]],
]:
    """
    创建 Text2Cypher 查询节点，用于LangGraph工作流。

    返回
    -------
    Callable[[CypherQueryInputState], Dict[str, List[CypherQueryOutputState] | List[str]]]
        名为`cypher_query`的LangGraph节点。
    """

    async def cypher_query(
        state: Dict[str, Any],
    ) -> Dict[str, List[CypherQueryOutputState] | List[str]]:
        """
        执行Text2Cypher查询并返回结果。
        """
        errors = list()
        # 获取查询文本
        query = state.get("task", "")
        if not query:
            errors.append("未提供查询文本")
        # 使用 OpenAI 大模型执行查询/多跳/并行查询计划
        openai_kwargs: Dict[str, Any] = {
            "model": getattr(settings, "OPENAI_MODEL", "gpt-4o-mini"),
            "temperature": 0.7,
            "tags": ["research_plan"],
        }
        openai_api_key = getattr(settings, "OPENAI_API_KEY", None)
        if openai_api_key:
            openai_kwargs["openai_api_key"] = openai_api_key
        openai_api_base = getattr(settings, "OPENAI_API_BASE", None)
        if openai_api_base:
            openai_kwargs["openai_api_base"] = openai_api_base
        model = ChatOpenAI(**openai_kwargs)

        # 获取 Neo4j 图数据库连接
        try:
            neo4j_graph = get_neo4j_graph()
            logger.info("success to get Neo4j graph database connection")
        except Exception as e:
            logger.error(f"failed to get Neo4j graph database connection: {e}")

        # 创建自定义检索器实例，根据 Graph Schema 创建 Cypher 示例，用来引导大模型生成正确的 Cypher 查询语句
        cypher_retriever = FitnessCypherRetriever()

        # The current exercise dataset stores action names in English. Keep a
        # deterministic alias path for common Chinese exercise names so basic
        # action questions do not depend on the LLM guessing the English title.
        alias_rows = _query_exercise_alias(neo4j_graph, query)
        if alias_rows:
            return {
                "cyphers": [
                    CypherQueryOutputState(
                        **{
                            "task": state.get("task", ""),
                            "query": query,
                            "errors": errors,
                            "records": {"rows": alias_rows},
                            "steps": ["execute_cypher_alias_query"],
                        }
                    )
                ],
                "steps": ["execute_cypher_alias_query"],
            }

        entity_rows = _query_exercise_entity_vector(neo4j_graph, query)
        if entity_rows:
            return {
                "cyphers": [
                    CypherQueryOutputState(
                        **{
                            "task": state.get("task", ""),
                            "query": query,
                            "errors": errors,
                            "records": {"rows": entity_rows},
                            "steps": ["execute_exercise_entity_vector_query"],
                        }
                    )
                ],
                "steps": ["execute_exercise_entity_vector_query"],
            }

        # 根据自定义的 Cypher，引导大模型生成当前输入问题的 Cypher 查询语句
        try:
            neo4j_graph = get_neo4j_graph()
            logger.info("success to get Neo4j graph database connection")
        except Exception as e:
            logger.error(f"failed to get Neo4j graph database connection: {e}")
            errors.append(f"failed to get Neo4j graph database connection: {e}")
            # 返回错误状态而不是继续执行
            return {
                "cyphers": [
                    CypherQueryOutputState(
                        **{
                            "task": state.get("task", ""),
                            "query": query,
                            "errors": errors,
                            "records": {"result": []},
                            "steps": state.get("steps", []),
                        }
                    )
                ],
                "steps": state.get("steps", []),
            }

        # 创建自定义检索器，根据 Graph Schema 创建 Cypher语句，用来引导大模型生成正确的 Cypher 查询语句
        cypher_retriever = FitnessCypherRetriever()

        # 根据自定义的 Cypher语句，引导大模型生成当前输入问题的 Cypher 查询语句
        cypher_generation = create_text2cypher_generation_node(
            llm=model, graph=neo4j_graph, cypher_example_retriever=cypher_retriever
        )

        cypher_result = await cypher_generation(state)
        cypher_statement = ""
        if isinstance(cypher_result, dict):
            cypher_statement = cypher_result.get("statement", "")
            generation_steps = cypher_result.get("steps", [])
            if generation_steps:
                steps = state.get("steps", list())
                steps.extend(step for step in generation_steps if step not in steps)
                state["steps"] = steps
        elif isinstance(cypher_result, str):
            cypher_statement = cypher_result
        else:
            cypher_statement = str(cypher_result or "")

        state["statement"] = cypher_statement
        #  TODO: Example 1. 直接使用大模型生成 Cypher 查询语句
        """
        # 安装依赖
        pip install neo4j-graphrag
        
        from neo4j_graphrag.retrievers import Text2CypherRetriever
        from neo4j_graphrag.llm import OpenAILLM
        import time
        import pandas as pd
        from neo4j import GraphDatabase

        NEO4J_URI="bolt://localhost"
        NEO4J_USERNAME="neo4j"
        NEO4J_PASSWORD="Snowball2019"
        NEO4J_DATABASE="neo4j"

        driver = GraphDatabase.driver(
            NEO4J_URI, 
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
            )

        # 定义用户输入：
        examples = [
        "USER INPUT: 'Which actors starred in the Matrix?' QUERY: MATCH (p:Person)-[:ACTED_IN]->(m:Movie) WHERE m.title = 'The Matrix' RETURN p.name"
        ]

        # 初始化检索器
        retriever = Text2CypherRetriever(
            driver=driver,
            llm=client,
            neo4j_schema=neo4j_schema,  # 可以通过 retrieve_and_parse_schema_from_graph_for_prompts 获取动态的Schema
            examples=examples,
        )

        
        # 执行检索：
        query_text = "muyu 都有哪些朋友？"
        print(retriever.search(query_text=query_text))
        """

        #  验证生成的 Cypher 查询语句是否正确
        validate_cypher = create_text2cypher_validation_node(
            llm=model,
            graph=neo4j_graph,
            llm_validation=True,
        )

        #  获取执行Cypher查询的全部信息
        execute_info = await validate_cypher(state)

        #  执行 Cypher 查询语句
        execute_cypher = create_text2cypher_execution_node(
            graph=neo4j_graph, cypher=execute_info
        )

        final_result = await execute_cypher(state)

        # 封装 单次子任务执行的 输出结果并通过Pydantic模型限定格式
        return {
            "cyphers": [
                CypherQueryOutputState(
                        **{
                            "task": state.get("task", ""),
                            "query": query,
                            "statement": "",
                            "parameters":"",
                            "errors": errors,
                            "records": {"result": final_result["cyphers"][0]["records"]} if final_result.get("cyphers") and len(final_result["cyphers"]) > 0 else {"result": []},
                            "steps": ["execute_cypher_query"],
                        }
                    )
                ],
                "steps": ["execute_cypher_query"],
            }
  
    return cypher_query


def _query_exercise_alias(neo4j_graph: Any, query: str) -> List[Dict[str, Any]]:
    """Resolve common Chinese action names to the English dataset names."""
    query = normalize_exercise_query(query)
    aliases = {
        "深蹲": "squat",
        "飞鸟": "fly",
    }
    keyword = next((value for key, value in aliases.items() if key in query), "")
    if not keyword:
        return []

    rows = neo4j_graph.query(
        """
        MATCH (e:Exercise)-[:HAS_STEP]->(s:ExerciseStep)
        WHERE toLower(e.name) CONTAINS $keyword
          AND NOT toLower(e.name) CONTAINS 'row'
          AND NOT toLower(e.name) CONTAINS 'butterfly'
        OPTIONAL MATCH (e)-[:TARGETS_MUSCLE]->(m:Muscle)
        OPTIONAL MATCH (e)-[:USES_EQUIPMENT]->(eq:Equipment)
        WITH e, s, collect(DISTINCT m.name) AS muscles, collect(DISTINCT eq.name) AS equipment
        ORDER BY
          CASE
            WHEN e.name = 'squat to overhead reach' THEN 0
            WHEN e.name = 'band squat' THEN 1
            WHEN e.name = 'barbell zercher squat' THEN 2
            WHEN e.name = 'dumbbell fly' THEN 0
            WHEN e.name = 'dumbbell incline fly' THEN 1
            WHEN e.name = 'cable standing fly' THEN 2
            WHEN e.name = 'cable middle fly' THEN 3
            ELSE 10
          END,
          s.order
        RETURN coalesce(e.name_zh, e.name) AS 动作,
               e.name AS 动作英文,
               muscles AS 目标肌群,
               equipment AS 器械,
               e.gif_url AS 媒体,
               s.order AS 步骤序号,
               s.instruction AS 动作说明
        LIMIT 8
        """,
        params={"keyword": keyword},
    )
    return _localize_exercise_rows(rows or [])


def _query_exercise_entity_vector(neo4j_graph: Any, query: str) -> List[Dict[str, Any]]:
    """Semantic exercise entity recall for fuzzy Chinese action names."""
    try:
        from muscleking.app.services.exercise_entity_search import search_exercise_entities

        hits = search_exercise_entities(query, top_k=3)
    except Exception as exc:
        logger.warning("Exercise entity vector search failed: {}", exc)
        return []
    ids = [hit.get("exercise_id") for hit in hits if hit.get("exercise_id") and float(hit.get("score", 0.0)) >= 0.35]
    if not ids:
        return []
    rows = neo4j_graph.query(
        """
        UNWIND $ids AS exercise_id
        MATCH (e:Exercise {id: exercise_id})-[:HAS_STEP]->(s:ExerciseStep)
        OPTIONAL MATCH (e)-[:TARGETS_MUSCLE]->(m:Muscle)
        OPTIONAL MATCH (e)-[:USES_EQUIPMENT]->(eq:Equipment)
        WITH e, s, collect(DISTINCT m.name) AS muscles, collect(DISTINCT eq.name) AS equipment,
             [idx IN range(0, size($ids) - 1) WHERE $ids[idx] = e.id][0] AS rank
        ORDER BY rank, s.order
        RETURN coalesce(e.name_zh, e.name) AS 动作,
               e.name AS 动作英文,
               muscles AS 目标肌群,
               equipment AS 器械,
               e.gif_url AS 媒体,
               s.order AS 步骤序号,
               s.instruction AS 动作说明
        LIMIT 10
        """,
        params={"ids": ids},
    )
    return _localize_exercise_rows(rows or [])


def _localize_exercise_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Translate common exercise result labels from the English dataset to Chinese."""
    localized: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        original_name = str(item.get("动作英文") or item.get("动作") or "")
        translated_name = translate_exercise_name(original_name)
        if translated_name and translated_name != original_name:
            item["动作英文"] = original_name
            item["动作"] = str(item.get("动作") or translated_name)
        item["目标肌群"] = translate_terms(item.get("目标肌群"))
        item["器械"] = translate_terms(item.get("器械"))
        localized.append(item)
    return localized
