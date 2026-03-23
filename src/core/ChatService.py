"""
ChatService - 对话服务

职责:
- 多会话管理
- 会话超时清理
- 共享资源管理 (RAG, Reranker)
- 对外接口: generate_response_async()
"""

import logging
import threading
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, AsyncGenerator, Any

from core.RAG import RAG
from core.RAGManager import RAGManager
from core.SessionManager import SessionManager
from core.AgenticRAG import build_agentic_rag_workflow
from utils.jinaReranker import JinaReranker

logger = logging.getLogger(__name__)


class ChatService:
    """对话服务,负责会话管理和资源管理"""

    def __init__(self, config, rag_manager: RAGManager, rerank_topk: int, session_timeout: int = 1800):
        """
        初始化 ChatService

        Args:
            config: 配置字典
            rag_manager: RAGManager 实例
            rerank_topk: Rerank 返回的 top-k chunks
            session_timeout: 会话超时时间(秒)
        """
        self.config = config
        self.session_timeout = session_timeout
        self.sessions_lock = threading.Lock()

        # 会话管理
        self.sessions: Dict[str, Dict] = {}  # session_id -> {"manager": SessionManager, "timestamp": datetime}

        # 初始化共享资源
        logger.info("Initializing shared resources...")

        # Reranker
        reranker = JinaReranker(
            api_key=config.get('rerank_model'),
            model=config.get('rerank_model_name', 'jina-reranker-v3'),
        )
        reranker_lock = threading.Lock()

        # RAG 组件
        self.rag = RAG(rag_manager, reranker, reranker_lock, rerank_topk)

        # Workflow (单例,所有 session 共享)
        self.workflow = build_agentic_rag_workflow()

        logger.info("ChatService initialized successfully")

    def get_or_create_session(self, session_id: str) -> SessionManager:
        """
        获取或创建 SessionManager

        Args:
            session_id: 会话 ID

        Returns:
            SessionManager 实例
        """
        with self.sessions_lock:
            if session_id not in self.sessions:
                session_manager = SessionManager(session_id, self.config)
                self.sessions[session_id] = {
                    'manager': session_manager,
                    'timestamp': datetime.now()
                }
                logger.info(f"Created new session: {session_id}")
            else:
                # 更新时间戳
                self.sessions[session_id]['timestamp'] = datetime.now()

        return self.sessions[session_id]['manager']

    def cleanup_old_sessions(self):
        """清理过期会话"""
        current_time = datetime.now()
        timeout_delta = timedelta(seconds=self.session_timeout)

        with self.sessions_lock:
            expired = [
                sid for sid, data in self.sessions.items()
                if current_time - data['timestamp'] > timeout_delta
            ]

            for sid in expired:
                del self.sessions[sid]
                logger.info(f"Removed expired session {sid}")

    async def generate_response_async(
        self,
        question: str,
        session_id: str,
        mode: str = "quick"
    ) -> Tuple[str, str]:
        """
        统一的对外接口 (非流式)

        Args:
            question: 用户问题
            session_id: 会话 ID
            mode: 运行模式 ("quick" 或 "planning")
                - quick: 快速模式，简单拆解，快速检索
                - planning: 规划模式，深度思考，多角度分析

        Returns:
            final_answer: 最终答案
            chat_history: 对话历史字符串
        """
        session_manager = self.get_or_create_session(session_id)
        self.cleanup_old_sessions()

        logger.info(f"[Session {session_id}] Processing query (mode={mode}): {question}")

        try:
            # 根据模式设置最大迭代次数
            max_iterations = 2 if mode == "quick" else 1

            # 初始化状态
            initial_state = {
                "original_query": question,
                "chat_history": session_manager.chat_history.copy(),
                "mode": mode,  # 设置运行模式
                "rag": self.rag,
                "session_manager": session_manager,

                # 初始化空状态
                "need_rag": False,
                "sub_queries": [],
                "query_time": "",
                "sub_query_contexts": {},
                "tool_results": {},
                "sub_answers": {},
                "final_answer": "",
                "is_complete": False,
                "missing_info": [],
                "iteration": 0,
                "max_iterations": max_iterations
            }

            # 执行 Workflow
            final_state = await self.workflow.ainvoke(initial_state)

            final_answer = final_state["final_answer"]

            # 更新对话历史
            session_manager.add_to_chat_history("user", question)
            session_manager.add_to_chat_history("assistant", final_answer)

            # 获取对话历史字符串
            chat_history = session_manager.get_chat_history_string()

            logger.info(f"[Session {session_id}] Response generated successfully")

            return final_answer, chat_history

        except Exception as e:
            logger.error(f"[Session {session_id}] Error in generate_response_async: {str(e)}", exc_info=True)
            return "抱歉,处理您的问题时出现错误。", ""

    async def generate_response_stream(
        self,
        question: str,
        session_id: str,
        mode: str = "quick"
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        流式接口 - 实时返回每个节点的执行结果

        Args:
            question: 用户问题
            session_id: 会话 ID
            mode: 运行模式 ("quick" 或 "planning")

        Yields:
            Dict containing node name and its output data
        """
        session_manager = self.get_or_create_session(session_id)
        self.cleanup_old_sessions()

        logger.info(f"[Session {session_id}] Starting stream (mode={mode}): {question}")

        try:
            max_iterations = 2 if mode == "quick" else 2

            initial_state = {
                "original_query": question,
                "chat_history": session_manager.chat_history.copy(),
                "mode": mode,
                "rag": self.rag,
                "session_manager": session_manager,
                "need_rag": False,
                "sub_queries": [],
                "query_time": "",
                "sub_query_contexts": {},
                "tool_results": {},
                "sub_answers": {},
                "final_answer": "",
                "is_complete": False,
                "missing_info": [],
                "iteration": 0,
                "max_iterations": max_iterations
            }

            # Yield initial event
            yield {
                "event": "start",
                "data": {
                    "question": question,
                    "mode": mode,
                    "session_id": session_id
                }
            }

            final_answer = ""

            # Stream workflow execution
            async for event in self.workflow.astream(initial_state):
                # event is a dict like {"node_name": {output_data}}
                for node_name, node_output in event.items():
                    logger.info(f"[Session {session_id}] Node completed: {node_name}")

                    # Build streamable data based on node
                    stream_data = {"event": node_name}

                    if node_name == "planning":
                        stream_data["data"] = {
                            "sub_queries": node_output.get("sub_queries", []),
                            "need_rag": node_output.get("need_rag", False),
                            "query_time": node_output.get("query_time", "")
                        }
                    elif node_name == "retrieval":
                        # Don't send full context (too large), just indicate completion
                        contexts = node_output.get("sub_query_contexts", {})
                        stream_data["data"] = {
                            "retrieved_queries": list(contexts.keys()),
                            "context_lengths": {q: len(c) for q, c in contexts.items()}
                        }
                    elif node_name == "tool_execution":
                        stream_data["data"] = {
                            "tool_results": node_output.get("tool_results", {})
                        }
                    elif node_name == "synthesis":
                        stream_data["data"] = {
                            "sub_answers": node_output.get("sub_answers", {}),
                            "final_answer": node_output.get("final_answer", "")
                        }
                        final_answer = node_output.get("final_answer", "")
                    elif node_name == "validation":
                        stream_data["data"] = {
                            "is_complete": node_output.get("is_complete", True),
                            "missing_info": node_output.get("missing_info", []),
                            "iteration": node_output.get("iteration", 0)
                        }
                    else:
                        stream_data["data"] = node_output

                    yield stream_data

            # Update chat history after completion
            if final_answer:
                session_manager.add_to_chat_history("user", question)
                session_manager.add_to_chat_history("assistant", final_answer)

            # Yield completion event
            yield {
                "event": "complete",
                "data": {
                    "final_answer": final_answer,
                    "session_id": session_id
                }
            }

            logger.info(f"[Session {session_id}] Stream completed successfully")

        except Exception as e:
            logger.error(f"[Session {session_id}] Stream error: {str(e)}", exc_info=True)
            yield {
                "event": "error",
                "data": {
                    "message": str(e)
                }
            }

    def __del__(self):
        """清理资源"""
        try:
            logger.info("ChatService cleanup started")
            with self.sessions_lock:
                self.sessions.clear()
            logger.info("ChatService cleanup completed")
        except Exception as e:
            logger.error(f"Error during ChatService cleanup: {str(e)}")
