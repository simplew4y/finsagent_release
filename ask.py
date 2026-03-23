#!/usr/bin/env python3
"""
ask.py - 命令行单问题问答脚本

用法:
    python ask.py "你的问题" [--config config/production.yaml] [--collection aapl] [--mode quick]
"""

import argparse
import asyncio
import logging
import os
import sys
import threading

import yaml

# 把 src 加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_rag_manager(config: dict, collection: str, top_k: int):
    """
    用 OpenAIEmbeddings（API）代替 HuggingFaceEmbeddings（本地），
    手动组装 RAGManager 所需的内部状态，绕过其 __new__ 单例和本地模型加载。
    """
    from langchain_openai import OpenAIEmbeddings
    from langchain_chroma import Chroma
    from utils.EnsembleRetriever import EnsembleRetriever

    embeddings = OpenAIEmbeddings(
        base_url=config["embeddings_base_url"],
        api_key=config["embeddings_api_key"],
        model=config["embeddings_model_name"],
    )

    persist_dir = config["persist_directory"]

    chroma = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=os.path.join(persist_dir, "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    ts_chroma = Chroma(
        collection_name=f"ts_{collection}",
        embedding_function=embeddings,
        persist_directory=os.path.join(persist_dir, "ts_chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )

    # table_chroma 可选
    table_chroma = None
    table_chroma_path = os.path.join(persist_dir, "table_chroma")
    if os.path.isdir(table_chroma_path):
        try:
            table_chroma = Chroma(
                collection_name=collection,
                embedding_function=embeddings,
                persist_directory=table_chroma_path,
                collection_metadata={"hnsw:space": "cosine"},
            )
        except Exception:
            pass

    bm25_dir = os.path.join(persist_dir, "bm25_index", collection)
    retriever = EnsembleRetriever(
        bm25_dir, chroma, ts_chroma, top_k,
        embeddings,
        table_k=top_k if table_chroma else 0,
        table_chroma=table_chroma,
        enable_expand=True,
    )

    # 构造一个最小化的 rag_manager 鸭子对象，供 RAG 使用
    class _MinimalRAGManager:
        def __init__(self):
            self._retrievers = [retriever]
            self._retriever_lock = threading.Lock()

    return _MinimalRAGManager()


async def ask(question: str, config: dict, collection: str, mode: str, top_k: int) -> str:
    from core.RAG import RAG
    from core.SessionManager import SessionManager
    from core.AgenticRAG import build_agentic_rag_workflow
    from utils.jinaReranker import JinaReranker

    # 初始化组件
    rag_manager = build_rag_manager(config, collection, top_k)

    reranker = JinaReranker(
        api_key=config["rerank_model"],
        model=config.get("rerank_model_name", "jina-reranker-v3"),
    )
    reranker_lock = threading.Lock()

    rag = RAG(rag_manager, reranker, reranker_lock, top_k=config.get("rerank_topk", 5))

    session_manager = SessionManager(session_id="ask_session", config=config)
    workflow = build_agentic_rag_workflow()

    max_iterations = 2 if mode == "quick" else 1

    initial_state = {
        "original_query": question,
        "chat_history": [],
        "mode": mode,
        "rag": rag,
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
        "max_iterations": max_iterations,
    }

    final_state = await workflow.ainvoke(initial_state)
    return final_state["final_answer"]


def main():
    parser = argparse.ArgumentParser(description="FinSagent 单问题问答")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--config", default="local_run/config.yaml", help="配置文件路径")
    parser.add_argument("--collection", default="aapl", help="Chroma collection 名称")
    parser.add_argument("--mode", choices=["quick", "planning"], default="quick", help="运行模式")
    parser.add_argument("--top-k", type=int, default=5, help="检索 top-k chunks")
    parser.add_argument("--verbose", action="store_true", help="显示详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_config(args.config)
    answer = asyncio.run(ask(args.question, config, args.collection, args.mode, args.top_k))
    print(answer)


if __name__ == "__main__":
    main()
