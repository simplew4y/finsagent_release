import json
import logging
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END

from prompts.agent_prompt import FINAL_SYNTHESIS_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    """LangGraph 状态定义"""

    # ===== 输入层 =====
    original_query: str                      # 用户原始问题
    qa_history: List[Dict]                   # 历史对话记录
    chat_manager: object                     # ChatManager 实例
    rag_manager: object                      # RAGManager 实例

    # ===== Planning 阶段 =====
    need_rag: bool                           # 是否需要 RAG 检索
    sub_queries: List[str]                   # 拆解后的子问题列表
    query_time: str                          # 查询时间（YYYY-MM-DD）

    # ===== Retrieval 阶段 =====
    sub_query_contexts: Dict[str, str]       # 每个 sub-query 对应的 RAG context

    # ===== Tool Execution 阶段 =====
    tool_results: Dict                       # 工具调用结果字典

    # ===== Synthesis 阶段 =====
    sub_answers: Dict[str, str]              # 每个 sub-query 对应的答案
    final_answer: str                        # 最终生成的答案

    # ===== Validation 阶段 =====
    is_complete: bool                        # 答案是否完整
    missing_info: List[str]                  # 缺失的信息描述列表

    # ===== 循环控制 =====
    iteration: int                           # 当前迭代次数
    max_iterations: int                      # 最大迭代次数（默认 3）


async def planning_node(state: AgentState) -> Dict[str, Any]:
    """
    问题分解节点
    复用原有的 if_query_rag_and_rewrite 逻辑
    """
    question = state["original_query"]
    qa_history = state["qa_history"]
    chat_manager = state["chat_manager"]

    logger.info(f"Planning node processing question: {question}")

    # 调用原有的问题改写逻辑
    rewrittens = chat_manager.if_query_rag_and_rewrite(question, qa_history)

    # 确保 rewrittens 是列表格式
    if isinstance(rewrittens, str):
        rewrittens = [rewrittens]

    return {
        "need_rag": chat_manager.need_rag,
        "sub_queries": rewrittens,
        "query_time": chat_manager.query_time.strftime("%Y-%m-%d"),
        "iteration": 0,
        "max_iterations": 3
    }


async def retrieval_node(state: AgentState) -> Dict[str, Any]:
    """
    检索节点
    支持初次检索和补充检索
    """
    rag_manager = state["rag_manager"]
    chat_manager = state["chat_manager"]

    # 如果有缺失信息，只搜索缺失信息；否则搜索原始的 sub_queries
    missing_info = state.get("missing_info", [])
    if missing_info:
        queries_to_search = missing_info
        logger.info(f"补充检索缺失信息: {queries_to_search}")
    else:
        queries_to_search = state["sub_queries"].copy()
        logger.info(f"初次检索 sub_queries: {queries_to_search}")

    # 检索所有子问题，保存每个 query 对应的 context
    sub_query_contexts = {}

    for query in queries_to_search:
        logger.info(f"Processing sub-question: {query}")

        retriever = rag_manager._retrievers[0]
        retriever_content = retriever.invoke(query)

        logger.debug(f"Retriever content: {retriever_content}")

        # 复用原有的rerank逻辑
        from core.ChatService import get_rag_content
        current_context, _ = get_rag_content(
            chat_manager, retriever_content, query, chat_manager.query_time, retriever
        )

        logger.info(current_context)

        # 保存每个 query 对应的 context
        sub_query_contexts[query] = current_context

    return {
        "sub_query_contexts": sub_query_contexts
    }


async def tool_execution_node(state: AgentState) -> Dict[str, Any]:
    """
    工具调用节点
    复用原有的 process_tool_calls 逻辑
    """
    chat_manager = state["chat_manager"]

    logger.info("Tool execution node started")

    # 构建消息历史 - 简化版本，暂时返回空的工具结果
    # TODO: 如果需要工具调用，可以在这里实现
    tool_results = {}

    return {"tool_results": tool_results}


async def synthesis_node(state: AgentState) -> Dict[str, Any]:
    """
    答案生成节点
    分两步生成：
    1. 先对每个 sub-query 生成答案
    2. 再基于所有 sub-answers 生成最终答案
    """
    chat_manager = state["chat_manager"]
    sub_query_contexts = state.get("sub_query_contexts", {})
    accumulated_sub_answers = state.get("sub_answers", {})

    logger.info("Synthesis node generating answer")

    # 步骤1: 对每个 sub-query 生成答案
    new_sub_answers = {}
    lang = '中文' if any('\u4e00' <= char <= '\u9fff' for char in state["original_query"]) else 'English'

    for query, context in sub_query_contexts.items():
        logger.info(f"生成 sub-query 答案: {query}")

        # 为每个 sub-query 生成答案
        response = chat_manager.chat_internal(
            user_input=query,
            rag_context=context,
            rag_docu_time=state.get("query_time"),
            lang=lang,
            stream=False
        )

        sub_answer = response.choices[0].message.content if response else "抱歉，生成答案时出错。"
        new_sub_answers[query] = sub_answer
        logger.info(f"Sub-answer: {sub_answer}")

    # 步骤2: 基于所有 sub-answers 生成最终答案
    logger.info("基于 sub-answers 生成最终答案")

    accumulated_sub_answers.update(new_sub_answers)

    # 构建包含所有 sub-answers 的上下文
    final_answer_context = "\n\n".join([
        f"Sub-query: {query}\nAnswer: {answer}"
        for query, answer in accumulated_sub_answers.items()
    ])

    # 如果有工具结果，也添加到 context
    tool_results = state.get("tool_results", {})
    if tool_results:
        tool_info = "实时市场数据:\n" + json.dumps(tool_results, indent=2, ensure_ascii=False)
        final_answer_context = f"{tool_info}\n\n{final_answer_context}"

    logger.info(f"[Synthesis] 最终答案上下文: \n{final_answer_context}")

    # 生成最终答案
    # 不再使用 chat_internal
    # final_response = chat_manager.chat_internal(
    #     user_input=state["original_query"],
    #     rag_context=final_answer_context,
    #     rag_docu_time=state.get("query_time"),
    #     lang=lang,
    #     stream=False
    # )

    prompt = FINAL_SYNTHESIS_PROMPT_TEMPLATE.format(
        original_query=state['original_query'],
        sub_answers=final_answer_context,
        lang=lang
    )

    messages = [{"role": "user", "content": prompt}]
    final_answer = ""

    try:
        response = chat_manager.llm.chat.completions.create(
            model=chat_manager.model_name,
            messages=messages,
            temperature=0,
            max_tokens=512
        )
        final_answer = final_answer = response.choices[0].message.content
    except Exception as e:
        print(f"Error during final synthesis LLM call: {e}")

    return {
        "sub_answers": accumulated_sub_answers,
        "final_answer": final_answer
    }


async def validation_node(state: AgentState) -> Dict[str, Any]:
    """
    答案验证节点
    判断答案完整性并识别缺失信息
    """
    chat_manager = state["chat_manager"]
    question = state["original_query"]
    answer = state["final_answer"]
    sub_queries = state["sub_queries"]

    logger.info("Validation node checking answer completeness")

    # 构建验证 prompt
    validation_prompt = f"""你是一个答案质量评估专家。请判断以下答案是否完整回答了用户的问题。

用户问题: {question}
子问题列表: {sub_queries}

当前答案:
{answer}

请**严格**按以下 **JSON 格式**回答，不要包含任何额外的解释或文本，确保输出可以直接被解析：
{{
  "完整性": "[是/否]",
  "原因": "[简要说明]",
  "缺失信息": [
    "[具体、可检索的缺失信息查询 1]",
    "[具体、可检索的缺失信息查询 2]",
    ...
  ]
}}

要求:
1. 如果所有子问题都被回答，则判断为"是"
2. 如果答案含糊或缺少关键数据，判断为"否"
3. "缺失信息"字段的值必须是一个 **JSON 字符串数组（列表）**。
4. 列表中的每个元素必须是**可以立即用于检索**的、具体的、原子化的查询。
5. 在无法直接搜到结果时，优先将用户问题或未回答的子问题拆解成更原子化或更具体的查询（例如将"2023年各季度的销量"拆解为"2023年Q1销量"、"2023年Q2销量"等）。
6. 如果"完整性"为"是"，则"缺失信息"字段的值应为**空列表 `[]`**。

**示例（针对用户问题: 极氪 2023 年每个季度的研发费用？）：**

{{
  "完整性": "否",
  "原因": "答案中未提供任何季度的研发费用数据。",
  "缺失信息": [
    "极氪2023年第一季度研发费用",
    "极氪2023年第二季度研发费用",
    "极氪2023年第三季度研发费用",
    "极氪2023年第四季度研发费用"
  ]
}}

===
开始输出回答
"""

    try:
        # 构建消息
        messages = [{"role": "user", "content": validation_prompt}]

        # 调用LLM进行验证
        response = chat_manager.llm.chat.completions.create(
            model=chat_manager.model_name,
            messages=messages,
            temperature=0,
            max_tokens=512,
            response_format={"type": "json_object"}
        )

        response_text = response.choices[0].message.content

        logger.info(f"Validating 答案: {state['final_answer']}")
        logger.info(f"Validation 结果: \n{response_text}")

        # 解析验证结果
        json_text = response_text.strip()
        try:
            if json_text.startswith("```json"):
                json_text = json_text.replace("```json", "").replace("```", "")
            
            validation_result = json.loads(json_text)

            is_complete = validation_result.get("完整性", "").strip() == "是"
            missing_info_list = validation_result.get("缺失信息", [])
        
        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败: {e}")
            is_complete = False
            missing_info_list = [f"重新尝试检索用户问题: {state['question']}"]

        return {
            "is_complete": is_complete,
            "missing_info": missing_info_list,
            "iteration": state["iteration"] + 1
        }

    except Exception as e:
        logger.error(f"Validation失败: {str(e)}")
        # 验证失败时默认认为答案完整，避免无限循环
        return {
            "is_complete": True,
            "missing_info": "",
            "iteration": state["iteration"] + 1
        }


def build_agentic_rag_workflow() -> StateGraph:
    """
    构建 Agentic RAG 工作流
    """

    # 创建状态图
    workflow = StateGraph(AgentState)

    # ===== 添加节点 =====
    workflow.add_node("planning", planning_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("tool_execution", tool_execution_node)
    workflow.add_node("synthesis", synthesis_node)
    workflow.add_node("validation", validation_node)

    # ===== 设置入口点 =====
    workflow.set_entry_point("planning")

    # ===== 条件边 1: Planning 后决定是否需要 RAG =====
    def should_retrieve(state: AgentState) -> str:
        """根据 need_rag 决定下一步"""
        if state["need_rag"]:
            return "retrieval"
        else:
            return "tool_execution"  # 不需要 RAG 直接调用工具

    workflow.add_conditional_edges(
        "planning",
        should_retrieve,
        {
            "retrieval": "retrieval",
            "tool_execution": "tool_execution"
        }
    )

    # ===== 固定边: Retrieval → Tool Execution =====
    workflow.add_edge("retrieval", "tool_execution")

    # ===== 固定边: Tool Execution → Synthesis =====
    workflow.add_edge("tool_execution", "synthesis")

    # ===== 固定边: Synthesis → Validation =====
    workflow.add_edge("synthesis", "validation")

    # ===== 条件边 2: Validation 后决定是否继续迭代 =====
    def should_continue(state: AgentState) -> str:
        """根据完整性和迭代次数决定下一步"""
        if state["is_complete"]:
            logger.info("答案已完整，结束流程")
            return "end"
        elif state["iteration"] >= state["max_iterations"]:
            logger.warning(f"达到最大迭代次数 {state['max_iterations']}，强制结束")
            return "end"
        else:
            logger.info(f"答案不完整，开始第 {state['iteration']} 次补充检索")
            return "retrieval"

    workflow.add_conditional_edges(
        "validation",
        should_continue,
        {
            "retrieval": "retrieval",
            "end": END
        }
    )

    # ===== 编译图 =====
    app = workflow.compile()

    return app


async def answer_with_agentic_rag(
    chat_manager,
    rag_manager,
    user_query: str
) -> str:
    """
    使用 Agentic RAG 回答问题

    Args:
        chat_manager: ChatManager 实例
        rag_manager: RAGManager 实例
        user_query: 用户问题

    Returns:
        最终答案字符串
    """

    # 构建工作流
    workflow = build_agentic_rag_workflow()

    # 初始化状态
    initial_state = AgentState(
        original_query=user_query,
        qa_history=chat_manager.qa_history,
        chat_manager=chat_manager,
        rag_manager=rag_manager,

        # 初始化空值
        need_rag=False,
        sub_queries=[],
        query_time="",
        sub_query_contexts={},
        tool_results={},
        sub_answers={},
        final_answer="",
        is_complete=False,
        missing_info=[],

        # 循环控制
        iteration=0,
        max_iterations=3
    )

    # 执行工作流
    try:
        final_state = await workflow.ainvoke(initial_state)

        # 更新 QA 历史
        chat_manager.add_to_qa_history(
            user_query,
            final_state["final_answer"]
        )

        return final_state["final_answer"]

    except Exception as e:
        logger.error(f"Agentic RAG 执行失败: {str(e)}")
        return "抱歉，处理您的问题时出现错误。"