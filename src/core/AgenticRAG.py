import json
import logging
from typing import TypedDict, List, Dict, Any
from datetime import datetime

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
    retrieved_docs: List[str]                # 检索到的文档
    rag_context: str                         # 格式化后的 RAG 上下文

    # ===== Tool Execution 阶段 =====
    tool_results: Dict                       # 工具调用结果字典

    # ===== Synthesis 阶段 =====
    final_answer: str                        # 最终生成的答案

    # ===== Validation 阶段 =====
    is_complete: bool                        # 答案是否完整
    missing_info: str                        # 缺失的信息描述

    # ===== 循环控制 =====
    iteration: int                           # 当前迭代次数
    max_iterations: int                      # 最大迭代次数（默认 3）


def planning_node(state: AgentState) -> Dict[str, Any]:
    """
    问题分解节点
    复用原有的 if_query_rag 逻辑
    """
    question = state["original_query"]
    qa_history = state["qa_history"]
    chat_manager = state["chat_manager"]

    logger.info(f"Planning node processing question: {question}")

    # 调用原有的问题改写逻辑
    rewrittens = chat_manager.if_query_rag(question, qa_history)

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


def retrieval_node(state: AgentState) -> Dict[str, Any]:
    """
    检索节点
    支持初次检索和补充检索
    """
    sub_queries = state["sub_queries"].copy()
    rag_manager = state["rag_manager"]
    chat_manager = state["chat_manager"]

    logger.info(f"Retrieval node processing queries: {sub_queries}")

    # 如果是补充检索，添加缺失信息到查询列表
    if state.get("missing_info"):
        sub_queries.append(state["missing_info"])
        logger.info(f"补充检索: {state['missing_info']}")

    # 检索所有子问题
    all_docs = []
    all_contexts = []

    for query in sub_queries:
        logger.info(f"Processing sub-question: {query}")

        # 使用第一个retriever进行检索，不使用HyDe chunks（当前系统已禁用）
        retriever = rag_manager._retrievers[0]
        retriever_content = retriever.invoke(query, [])

        # 复用原有的rerank逻辑
        from core.ChatService import get_rag_content
        current_context, _ = get_rag_content(
            chat_manager, retriever_content, query, chat_manager.query_time, retriever
        )

        all_contexts.append(current_context)
        all_docs.extend([chunk['page_content'] for chunk in retriever_content])

    # 合并所有上下文
    rag_context = "\n\n".join(all_contexts)

    # 累加到已有的retrieved_docs
    existing_docs = state.get("retrieved_docs", [])
    updated_docs = existing_docs + all_docs

    return {
        "retrieved_docs": updated_docs,
        "rag_context": rag_context
    }


def tool_execution_node(state: AgentState) -> Dict[str, Any]:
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


def synthesis_node(state: AgentState) -> Dict[str, Any]:
    """
    答案生成节点
    复用原有的 chat_async 逻辑
    """
    chat_manager = state["chat_manager"]

    logger.info("Synthesis node generating answer")

    # 构建完整的 RAG context
    rag_context = state.get("rag_context", "")

    # 如果有工具结果，追加到 context
    tool_results = state.get("tool_results", {})
    if tool_results:
        tool_info = "\n\n实时市场数据:\n" + json.dumps(tool_results, indent=2, ensure_ascii=False)
        rag_context = f"{tool_info}\n\n{rag_context}" if rag_context else tool_info

    # 调用原有的答案生成逻辑
    lang = '中文' if any('\u4e00' <= char <= '\u9fff' for char in state["original_query"]) else 'English'

    # 使用chat_internal方法生成答案
    response = chat_manager.chat_internal(
        user_input=state["original_query"],
        rag_context=rag_context,
        rag_docu_time=state.get("query_time"),
        lang=lang,
        stream=False
    )

    # 提取答案文本
    answer = response.choices[0].message.content if response else "抱歉，生成答案时出错。"

    return {"final_answer": answer}


def validation_node(state: AgentState) -> Dict[str, Any]:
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

请按以下格式回答:
完整性: [是/否]
原因: [简要说明]
缺失信息: [如果不完整，用一个具体的检索问题描述缺少什么，如"2024年Q3的销量数据"]

要求:
1. 如果所有子问题都被回答，则判断为"是"
2. 如果答案含糊或缺少关键数据，判断为"否"
3. "缺失信息"必须是可以直接用于检索的具体问题
"""

    try:
        # 构建消息
        messages = [{"role": "user", "content": validation_prompt}]

        # 调用LLM进行验证
        response = chat_manager.llm.chat.completions.create(
            model=chat_manager.model_name,
            messages=messages,
            temperature=0,
            max_tokens=200
        )

        response_text = response.choices[0].message.content
        logger.info(f"Validation 结果: {response_text}")

        # 解析验证结果
        lines = response_text.strip().split("\n")
        is_complete = "是" in lines[0]
        missing_info = ""

        if not is_complete:
            for line in lines:
                if line.startswith("缺失信息"):
                    missing_info = line.split(":", 1)[1].strip()
                    break

        return {
            "is_complete": is_complete,
            "missing_info": missing_info,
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


class SimpleWorkflow:
    """简化的工作流实现，模拟LangGraph的功能"""

    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self.conditional_edges = {}
        self.entry_point = None

    def add_node(self, name: str, func):
        self.nodes[name] = func

    def add_edge(self, from_node: str, to_node: str):
        if from_node not in self.edges:
            self.edges[from_node] = []
        self.edges[from_node].append(to_node)

    def add_conditional_edges(self, from_node: str, condition_func, mapping: Dict[str, str]):
        self.conditional_edges[from_node] = (condition_func, mapping)

    def set_entry_point(self, node: str):
        self.entry_point = node

    def run(self, initial_state: AgentState) -> AgentState:
        """执行工作流"""
        current_node = self.entry_point
        state = initial_state.copy()

        while current_node and current_node != "END":
            logger.info(f"执行节点: {current_node}")

            # 执行当前节点
            if current_node in self.nodes:
                result = self.nodes[current_node](state)
                state.update(result)

            # 确定下一个节点
            next_node = None

            # 检查是否有条件边
            if current_node in self.conditional_edges:
                condition_func, mapping = self.conditional_edges[current_node]
                condition_result = condition_func(state)
                next_node = mapping.get(condition_result)
            # 检查是否有固定边
            elif current_node in self.edges:
                next_node = self.edges[current_node][0]  # 取第一个边

            current_node = next_node

        return state


def build_agentic_rag_workflow() -> SimpleWorkflow:
    """
    构建 Agentic RAG 工作流
    """

    # 创建工作流
    workflow = SimpleWorkflow()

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
            "end": "END"
        }
    )

    return workflow


def answer_with_agentic_rag(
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
        retrieved_docs=[],
        rag_context="",
        tool_results={},
        final_answer="",
        is_complete=False,
        missing_info="",

        # 循环控制
        iteration=0,
        max_iterations=3
    )

    # 执行工作流
    try:
        final_state = workflow.run(initial_state)

        # 更新 QA 历史
        chat_manager.add_to_qa_history(
            user_query,
            final_state["final_answer"]
        )

        return final_state["final_answer"]

    except Exception as e:
        logger.error(f"Agentic RAG 执行失败: {str(e)}")
        return "抱歉，处理您的问题时出现错误。"