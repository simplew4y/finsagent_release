"""
AgenticRAG - Agentic RAG Workflow

纯函数实现的 Workflow,通过 state 传递能力
"""

import ast
import json
import logging
import asyncio
from typing import TypedDict, List, Dict, Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import StateGraph, END

from prompts.agent_prompt import (
    FINAL_SYNTHESIS_PROMPT_TEMPLATE,
    VALIDATION_PROMPT_TEMPLATE,
    IF_QUERY_RAG_PROMPT_TEMPLATE,
    PLANNING_MODE_DECOMPOSE_PROMPT_TEMPLATE,
    SYS_PROMPT_TEMPLATE,
    QA_TEMPLATE_WITH_CONTEXT,
    QA_TEMPLATE_WITHOUT_CONTEXT
)
from utils.tools import get_stock_price, get_ipo_info

logger = logging.getLogger(__name__)

class AgentState(TypedDict):
    """LangGraph 状态定义"""

    # ===== 输入层 =====
    original_query: str                      # 用户原始问题
    chat_history: List[Dict]                 # 对话历史 [{"role": "user/assistant", "content": "..."}]
    mode: str                                # 运行模式: "quick" 或 "planning"

    # ===== 能力层引用 =====
    rag: object                              # RAG 组件
    session_manager: object                  # SessionManager (提供 LLM Client 和 Tools Schema)

    # ===== Planning 阶段 =====
    need_rag: bool                           # 是否需要 RAG 检索
    sub_queries: List[str]                   # 拆解后的子问题列表
    query_time: str                          # 查询时间（YYYY-MM-DD）

    # ===== Fact Check =====
    has_fact_check: bool                     # 是否需要事实校验
    fact_check_query: str                    # 事实校验的子问题
    fact_statement: str                      # 需要验证的事实陈述
    fact_check_passed: bool                  # 事实校验是否通过
    fact_check_issue: str                    # 事实校验失败的原因
    fact_check_correct_info: str             # 正确的事实信息（如果有）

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
    问题分解节点 (纯函数)
    支持两种模式:
    - quick: 简单拆解，快速检索
    - planning: 深度思考，多角度分析
    """
    question = state["original_query"]
    chat_history = state["chat_history"]
    session_manager = state["session_manager"]
    mode = state.get("mode", "quick")  # 默认 quick 模式

    logger.info(f"{'='*80}")
    logger.info(f"🧠 Planning Node: Question Decomposition (Mode: {mode.upper()})")
    logger.info(f"{'='*80}")
    logger.info(f"📥 Original Question: {question}")

    # 构建 chat_history 字符串用于 prompt
    chat_history_str = "\n".join([
        f"{msg['role']}: {msg['content']}"
        for msg in chat_history
    ])

    nowtime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    year = 2025

    # 根据模式选择不同的 prompt
    if mode == "planning":
        prompt = PLANNING_MODE_DECOMPOSE_PROMPT_TEMPLATE.format(
            question=question,
            qa_history=chat_history_str,
            nowtime=nowtime
        )
    else:  # quick mode
        prompt = IF_QUERY_RAG_PROMPT_TEMPLATE.format(
            question=question,
            qa_history=chat_history_str,
            nowtime=nowtime,
            year=year
        )

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question}
    ]

    # 调用 LLM
    try:
        response = session_manager.call_llm(messages, temperature=0, top_p=0.8)

        # 解析响应
        response_lines = response.choices[0].message.content.strip().split("\n")

        if mode == "planning" and len(response_lines) < 3:
            logger.error(f"❌ Invalid response format for planning mode, expected 3 lines, got {len(response_lines)}")
            # 使用默认值
            sub_queries = [question]
            query_time = datetime.now()
            need_rag = True
            has_fact_check = False
            fact_check_query = None
            fact_statement = None
        elif mode == "quick" and len(response_lines) < 4:
            logger.error(f"❌ Invalid response format for quick mode, expected 4 lines, got {len(response_lines)}")
            # 使用默认值
            sub_queries = [question]
            query_time = datetime.now()
            need_rag = True
            has_fact_check = False
            fact_check_query = None
            fact_statement = None
        else:
            sub_queries = ast.literal_eval(response_lines[0].strip())
            query_time = datetime.strptime(response_lines[1].strip(), "%Y-%m-%d")
            need_rag = "yes" in response_lines[2].strip().lower()

            # 解析事实校验信息 (仅在 quick 模式)
            if mode == "quick" and len(response_lines) >= 4:
                try:
                    fact_info = json.loads(response_lines[3].strip())
                    has_fact_check = fact_info.get("has_fact_check", False)
                    fact_statement = fact_info.get("fact_statement")
                except json.JSONDecodeError as e:
                    logger.error(f"❌ Failed to parse fact check info: {e}")
                    has_fact_check = False
                    fact_statement = None
            else:
                has_fact_check = False
                fact_statement = None

            # 提取事实校验问题
            fact_check_query = None
            regular_queries = []

            for q in sub_queries:
                if q.startswith("FACT_CHECK:"):
                    fact_check_query = q.replace("FACT_CHECK:", "").strip()
                else:
                    regular_queries.append(q)

            sub_queries = regular_queries

        # 确保 sub_queries 是列表
        if isinstance(sub_queries, str):
            sub_queries = [sub_queries]

        # Debug: 打印 planning 结果
        logger.info(f"{'▓'*80}")
        logger.info(f"✅ Planning Results:")
        logger.info(f"   📋 Regular Sub-Queries ({len(sub_queries)}):")
        for i, sq in enumerate(sub_queries, 1):
            logger.info(f"      {i}. {sq}")
        if has_fact_check and fact_check_query:
            logger.info(f"   🔍 Fact Check Query: {fact_check_query}")
            logger.info(f"   📌 Fact Statement: {fact_statement}")
        logger.info(f"   📅 Query Time: {query_time}")
        logger.info(f"   🔍 Need RAG: {need_rag}")
        logger.info(f"{'▓'*80}")

        return {
            "need_rag": need_rag,
            "sub_queries": sub_queries,
            "query_time": query_time.strftime("%Y-%m-%d"),
            "has_fact_check": has_fact_check,
            "fact_check_query": fact_check_query,
            "fact_statement": fact_statement,
            "fact_check_passed": True,  # 默认通过
            "iteration": 0
        }

    except Exception as e:
        logger.error(f"❌ Planning node failed: {str(e)}", exc_info=True)
        # 使用默认值
        return {
            "need_rag": True,
            "sub_queries": [question],
            "query_time": datetime.now().strftime("%Y-%m-%d"),
            "iteration": 0,
            "max_iterations": 3
        }


async def retrieval_node(state: AgentState) -> Dict[str, Any]:
    """
    检索节点 - 支持事实校验和早期中断
    """
    rag = state["rag"]
    session_manager = state["session_manager"]

    # 确定要检索的查询
    missing_info = state.get("missing_info", [])
    queries_to_search = missing_info if missing_info else state["sub_queries"]

    has_fact_check = state.get("has_fact_check", False)
    fact_check_query = state.get("fact_check_query")

    if missing_info:
        logger.info(f"补充检索缺失信息: {queries_to_search}")
    else:
        logger.info(f"初次检索 sub_queries: {queries_to_search}")

    query_time = datetime.strptime(state["query_time"], "%Y-%m-%d")

    logger.info(f"{'='*80}")
    logger.info(f"🔍 Retrieval Node: Starting Parallel Retrieval")
    logger.info(f"{'='*80}")
    logger.info(f"   Regular queries: {len(queries_to_search)}")
    if has_fact_check and fact_check_query:
        logger.info(f"   🔍 Fact check query: {fact_check_query}")

    def _retrieve_single_query(query: str):
        """单个 query 的检索"""
        try:
            rag_context, selected_chunks, time_info = rag.retrieve(query, query_time)
            return query, rag_context, selected_chunks, True
        except Exception as e:
            logger.error(f"❌ Retrieval failed for query '{query}': {str(e)}", exc_info=True)
            return query, "", [], False

    loop = asyncio.get_event_loop()

    # 如果有事实校验，先启动事实校验检索
    if has_fact_check and fact_check_query and not missing_info:  # 仅在初次检索时进行事实校验
        logger.info(f"🚀 Starting FACT CHECK retrieval first: {fact_check_query}")

        # 启动事实校验检索
        fact_check_future = loop.run_in_executor(None, _retrieve_single_query, fact_check_query)

        # 同时启动其他检索（但保留句柄用于取消）
        with ThreadPoolExecutor(max_workers=len(queries_to_search)) as executor:
            regular_futures = [
                loop.run_in_executor(executor, _retrieve_single_query, query)
                for query in queries_to_search
            ]

            # 等待事实校验完成
            fact_query, fact_context, fact_chunks, fact_success = await fact_check_future

            # 验证事实
            if fact_success and fact_context:
                logger.info(f"📊 Fact check retrieved {len(fact_chunks)} chunks, validating...")

                # 调用 LLM 验证事实
                validation_prompt = f"""Please verify whether the factual claim in the user's question is correct based on the retrieved information.

User's original question: {state['original_query']}
Factual claim to verify: {state.get('fact_statement', fact_check_query)}

Retrieved relevant information:
{fact_context}

Please respond in the following JSON format:
{{
    "is_correct": true/false,
    "confidence": "high/medium/low",
    "explanation": "Detailed explanation of the verification",
    "correct_fact": "If the fact is incorrect, provide the correct information here"
}}

Requirements:
1. Carefully compare the claimed fact with the retrieved information
2. Only mark as incorrect if there's clear evidence of discrepancy
3. Provide confidence level based on the clarity and completeness of the retrieved information
4. If incorrect, provide the correct fact in a clear, concise manner
"""

                try:
                    response = await session_manager.call_llm_async(
                        [{"role": "user", "content": validation_prompt}],
                        temperature=0,
                        response_format={"type": "json_object"}
                    )

                    fact_result_text = response.choices[0].message.content.strip()

                    # 清理可能的 markdown 代码块
                    if fact_result_text.startswith("```json"):
                        fact_result_text = fact_result_text.replace("```json", "").replace("```", "").strip()

                    fact_result = json.loads(fact_result_text)

                    is_correct = fact_result.get("is_correct", True)
                    confidence = fact_result.get("confidence", "low")

                    logger.info(f"{'▓'*80}")
                    logger.info(f"✅ Fact Check Result:")
                    logger.info(f"   Correct: {is_correct}")
                    logger.info(f"   Confidence: {confidence}")
                    logger.info(f"   Explanation: {fact_result.get('explanation', 'N/A')}")
                    if not is_correct:
                        logger.info(f"   Correct Fact: {fact_result.get('correct_fact', 'N/A')}")
                    logger.info(f"{'▓'*80}")

                    # 如果事实错误且置信度高或中，取消其他检索
                    if not is_correct and confidence in ["high", "medium"]:
                        logger.warning(f"⚠️ FACT CHECK FAILED - Cancelling other retrievals")

                        # 取消其他任务
                        for future in regular_futures:
                            future.cancel()

                        return {
                            "sub_query_contexts": {},
                            "fact_check_passed": False,
                            "fact_check_issue": fact_result.get("explanation", "事实错误"),
                            "fact_check_correct_info": fact_result.get("correct_fact", "")
                        }

                except Exception as e:
                    logger.error(f"❌ Fact validation failed: {str(e)}", exc_info=True)

            # 事实校验通过，等待其他检索完成
            logger.info(f"✅ Fact check passed, continuing with other retrievals")
            regular_results = await asyncio.gather(*regular_futures, return_exceptions=True)

            # 过滤掉被取消的任务
            regular_results = [r for r in regular_results if not isinstance(r, Exception)]

    else:
        # 没有事实校验，正常并行检索
        with ThreadPoolExecutor(max_workers=len(queries_to_search)) as executor:
            regular_futures = [
                loop.run_in_executor(executor, _retrieve_single_query, query)
                for query in queries_to_search
            ]
            regular_results = await asyncio.gather(*regular_futures)

    # 整理结果
    sub_query_contexts = {}
    for result in regular_results:
        if len(result) >= 3:
            query, rag_context, selected_chunks, success = result if len(result) == 4 else (*result, True)
            if success:
                sub_query_contexts[query] = rag_context

                logger.info(f"{'='*80}")
                logger.info(f"🔍 Retrieved for Sub-Query: {query}")
                logger.info(f"✅ Retrieved {len(selected_chunks)} chunks, total context length: {len(rag_context)} chars")

                for i, chunk in enumerate(selected_chunks, 1):
                    logger.info(f"📌 Chunk {i}/{len(selected_chunks)}")
                    logger.info(f"   Date Published: {chunk['metadata'].get('date_published', 'N/A')}")
                    logger.info(f"   Source: {chunk['metadata'].get('doc_id', 'N/A')}")
                    logger.info(f"   Bundle ID: {chunk.get('bundle_id', 'N/A')}")
                    logger.info(f"   Content: {chunk['page_content']}")
                logger.info(f"{'='*80}")

    return {
        "sub_query_contexts": sub_query_contexts,
        "fact_check_passed": True
    }


async def tool_execution_node(state: AgentState) -> Dict[str, Any]:
    """
    工具调用节点 (纯函数)
    """
    session_manager = state["session_manager"]

    logger.info("Tool execution node started")

    nowtime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 构建消息
    messages = [{
        "role": "system",
        "content": SYS_PROMPT_TEMPLATE.format(nowtime=nowtime)
    }]

    # 添加对话历史 (最近 10 条)
    if state["chat_history"]:
        messages.extend(state["chat_history"][-10:])

    # 添加当前问题
    messages.append({
        "role": "user",
        "content": state["original_query"]
    })

    try:
        # 调用 LLM 判断是否需要工具
        response = await session_manager.call_llm_async(
            messages,
            tools=session_manager.tools_schema,
            tool_choice="auto"
        )

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        tool_results = {}

        if tool_calls:
            # 工具映射
            available_functions = {
                "get_stock_price": get_stock_price,
                "get_ipo_info": get_ipo_info
            }

            # 执行工具
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_to_call = available_functions.get(function_name)

                if function_to_call:
                    function_args = json.loads(tool_call.function.arguments)
                    tool_output = function_to_call(**function_args)
                    tool_results[function_name] = tool_output
                    logger.info(f"Tool {function_name} executed: {tool_output}")
                else:
                    logger.warning(f"Tool {function_name} not found")

        return {"tool_results": tool_results}

    except Exception as e:
        logger.error(f"Tool execution failed: {str(e)}", exc_info=True)
        return {"tool_results": {}}


async def synthesis_node(state: AgentState) -> Dict[str, Any]:
    """
    答案生成节点
    支持并发生成多个 sub-query 的答案
    """
    session_manager = state["session_manager"]
    sub_query_contexts = state.get("sub_query_contexts", {})
    accumulated_sub_answers = state.get("sub_answers", {})

    logger.info("="*80)
    logger.info("💡 Synthesis Node: Generating Answers")
    logger.info("="*80)

    # 1. 并发对每个 sub-query 生成答案
    lang = '中文' if any('\u4e00' <= char <= '\u9fff' for char in state["original_query"]) else 'English'
    nowtime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    async def _generate_single_answer(query: str, context: str, idx: int):
        """
        为单个 sub-query 生成答案
        返回: (query, answer, idx)
        """
        try:
            if context:
                qa_prompt = QA_TEMPLATE_WITH_CONTEXT.format(
                    question=query,
                    context=context,
                    lang=lang
                )
            else:
                qa_prompt = QA_TEMPLATE_WITHOUT_CONTEXT.format(
                    question=query,
                    lang=lang
                )

            messages = [{
                "role": "system",
                "content": SYS_PROMPT_TEMPLATE.format(nowtime=nowtime)
            }, {
                "role": "user",
                "content": qa_prompt
            }]

            response = await session_manager.call_llm_async(messages, temperature=0)
            sub_answer = response.choices[0].message.content

            return query, sub_answer, idx

        except Exception as e:
            logger.error(f"❌ Failed to generate answer for '{query}': {str(e)}", exc_info=True)
            return query, "抱歉，生成答案时出错。", idx

    logger.info(f"🚀 Starting parallel answer generation for {len(sub_query_contexts)} queries")

    tasks = [
        _generate_single_answer(query, context, idx)
        for idx, (query, context) in enumerate(sub_query_contexts.items(), 1)
    ]

    results = await asyncio.gather(*tasks)

    new_sub_answers = {}

    for query, answer, idx in results:
        new_sub_answers[query] = answer

    for query, answer, idx in sorted(results, key=lambda x: x[2]):
        logger.info(f"{'='*80}")
        logger.info(f"📝 Sub-Answer of Query {idx}/{len(sub_query_contexts)}: {query}")
        logger.info(f"✅ Answer:")
        logger.info(f"{answer}")

    # 2. 合成最终答案
    accumulated_sub_answers.update(new_sub_answers)

    logger.info(f"{'='*80}")
    logger.info(f"🔀 Merging {len(accumulated_sub_answers)} Sub-Answers into Final Answer")
    logger.info(f"{'='*80}")

    final_answer_context = "\n\n".join([
        f"Sub-query: {query}\nAnswer: {answer}"
        for query, answer in accumulated_sub_answers.items()
    ])

    # 添加工具结果
    tool_results = state.get("tool_results", {})
    if tool_results:
        tool_info = "实时市场数据:\n" + json.dumps(tool_results, indent=2, ensure_ascii=False)
        final_answer_context = f"{tool_info}\n\n{final_answer_context}"
        logger.info(f"🔧 Added tool results to context")

    # 生成最终答案
    try:
        prompt = FINAL_SYNTHESIS_PROMPT_TEMPLATE.format(
            original_query=state['original_query'],
            sub_answers=final_answer_context,
            lang=lang
        )

        response = session_manager.call_llm(
            [{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=512
        )

        final_answer = response.choices[0].message.content

        # Debug: 打印最终答案
        logger.info(f"{'▓'*80}")
        logger.info(f"🎯 Final Answer Generated:")
        logger.info(f"{'▓'*80}")
        logger.info(f"{final_answer}")
        logger.info(f"{'▓'*80}")

    except Exception as e:
        logger.error(f"❌ Failed to generate final answer: {str(e)}", exc_info=True)
        # 降级策略：返回第一个 sub-answer
        final_answer = list(accumulated_sub_answers.values())[0] if accumulated_sub_answers else "抱歉，生成答案时出错。"

    return {
        "sub_answers": accumulated_sub_answers,
        "final_answer": final_answer
    }


async def fact_confirmation_node(state: AgentState) -> Dict[str, Any]:
    """
    事实确认节点
    当事实校验失败时，以自然语言询问用户确认
    """
    original_query = state["original_query"]
    fact_issue = state.get("fact_check_issue", "检测到问题中的事实信息可能不准确")
    correct_info = state.get("fact_check_correct_info", "")
    fact_statement = state.get("fact_statement", "")

    logger.warning(f"{'='*80}")
    logger.warning(f"⚠️ FACT CHECK FAILED - Entering Confirmation Node")
    logger.warning(f"{'='*80}")
    logger.warning(f"Original Query: {original_query}")
    logger.warning(f"Fact Statement: {fact_statement}")
    logger.warning(f"Issue: {fact_issue}")
    logger.warning(f"Correct Info: {correct_info}")

    # 判断语言
    lang = '中文' if any('\u4e00' <= char <= '\u9fff' for char in original_query) else 'English'

    # 生成友好的确认消息
    if lang == '中文':
        if correct_info:
            confirmation_message = f"""我在处理您的问题时，发现其中的事实信息可能存在偏差。

**您的问题**：{original_query}

**需要确认的信息**：{fact_statement if fact_statement else '问题中提到的事实'}

**检测到的问题**：{fact_issue}

**根据我检索到的信息**：{correct_info}

为了给您提供准确的答案，请您确认一下问题中的信息是否有误？如需修正，请重新提问。"""
        else:
            confirmation_message = f"""我在处理您的问题时，发现其中的事实信息可能存在偏差。

**您的问题**：{original_query}

**需要确认的信息**：{fact_statement if fact_statement else '问题中提到的事实'}

**检测到的问题**：{fact_issue}

为了给您提供准确的答案，请您核实一下问题中的信息是否准确？如需修正，请重新提问。"""
    else:
        if correct_info:
            confirmation_message = f"""I noticed a potential factual discrepancy in your question while processing it.

**Your Question**: {original_query}

**Information to Verify**: {fact_statement if fact_statement else 'The fact mentioned in the question'}

**Issue Detected**: {fact_issue}

**Based on Retrieved Information**: {correct_info}

To provide you with an accurate answer, could you please confirm whether the information in your question is correct? If corrections are needed, please rephrase your question."""
        else:
            confirmation_message = f"""I noticed a potential factual discrepancy in your question while processing it.

**Your Question**: {original_query}

**Information to Verify**: {fact_statement if fact_statement else 'The fact mentioned in the question'}

**Issue Detected**: {fact_issue}

To provide you with an accurate answer, could you please verify the information in your question? If corrections are needed, please rephrase your question."""

    logger.info(f"{'▓'*80}")
    logger.info(f"📝 Fact Confirmation Message:")
    logger.info(f"{confirmation_message}")
    logger.info(f"{'▓'*80}")

    return {
        "final_answer": confirmation_message,
        "is_complete": True
    }


async def validation_node(state: AgentState) -> Dict[str, Any]:
    """
    答案验证节点 (纯函数)
    """
    session_manager = state["session_manager"]

    logger.info("Validation node checking answer completeness")

    validation_prompt = VALIDATION_PROMPT_TEMPLATE.format(
        question=state["original_query"],
        sub_queries=state["sub_queries"],
        answer=state["final_answer"]
    )

    try:
        response = session_manager.call_llm(
            [{"role": "user", "content": validation_prompt}],
            temperature=0,
            max_tokens=512,
            response_format={"type": "json_object"}
        )

        # 解析 JSON
        response_text = response.choices[0].message.content.strip()

        if response_text.startswith("```json"):
            response_text = response_text.replace("```json", "").replace("```", "")

        validation_result = json.loads(response_text)

        is_complete = validation_result.get("完整性", "").strip() == "是"
        missing_info_list = validation_result.get("缺失信息", [])

        logger.info(f"Validation result: complete={is_complete}, missing={missing_info_list}")

        return {
            "is_complete": is_complete,
            "missing_info": missing_info_list,
            "iteration": state["iteration"] + 1
        }

    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error: {e}")
        # 默认认为完整,避免无限循环
        return {
            "is_complete": True,
            "missing_info": [],
            "iteration": state["iteration"] + 1
        }

    except Exception as e:
        logger.error(f"Validation failed: {str(e)}", exc_info=True)
        # 默认认为完整,避免无限循环
        return {
            "is_complete": True,
            "missing_info": [],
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
    workflow.add_node("fact_confirmation", fact_confirmation_node)  # 新增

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

    # ===== 条件边 2: Retrieval 后检查事实校验 =====
    def check_fact_validation(state: AgentState) -> str:
        """检查事实校验是否通过"""
        if not state.get("fact_check_passed", True):
            logger.warning("Fact check failed, routing to fact_confirmation")
            return "fact_confirmation"
        else:
            return "tool_execution"

    workflow.add_conditional_edges(
        "retrieval",
        check_fact_validation,
        {
            "tool_execution": "tool_execution",
            "fact_confirmation": "fact_confirmation"
        }
    )

    # ===== 固定边: Fact Confirmation → END =====
    workflow.add_edge("fact_confirmation", END)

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

    logger.info("Agentic RAG workflow compiled successfully")

    return app
