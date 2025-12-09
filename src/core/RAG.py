"""
RAG Component - 独立的检索增强生成组件

职责:
- 检索 (Retrieval)
- Rerank (重排序和时间加权)
- 格式化 (Format context for LLM)
"""

import logging
from typing import List, Dict, Tuple
from datetime import datetime

import torch

from core.RAGManager import RAGManager
from utils.profiler import profiler

logger = logging.getLogger(__name__)


class RAG:
    """独立的 RAG 组件,负责检索+Rerank+格式化"""

    def __init__(self, rag_manager: RAGManager, reranker, reranker_lock, top_k: int = 5):
        """
        初始化 RAG 组件

        Args:
            rag_manager: RAGManager 实例
            reranker: Reranker 模型
            reranker_lock: 线程锁,确保 reranker 线程安全
            top_k: 返回的 chunk 数量上限
        """
        self.rag_manager = rag_manager
        self.reranker = reranker
        self.reranker_lock = reranker_lock
        self.top_k = top_k
        self.similarity_threshold = 0.9

        logger.info(f"RAG component initialized with top_k={top_k}")

    @profiler.profile_function(name="rerank")
    def retrieve(self, query: str, query_time: datetime) -> Tuple[str, List[Dict], List[str]]:
        """
        完整的 RAG 检索流程
        Thread-safe: 使用 retriever_lock 保护检索操作，使用 reranker_lock 保护 rerank 操作

        Args:
            query: 查询问题
            query_time: 查询时间 (用于时间加权)

        Returns:
            rag_context: 格式化的上下文字符串
            selected_chunks: 检索到的 chunk 列表 (用于日志/调试)
            time_info_list: 时间信息列表
        """
        logger.info(f"RAG retrieving for query: {query}")

        # 1. 检索 (使用锁保护 retriever 访问，确保线程安全)
        retriever = self.rag_manager._retrievers[0]
        with self.rag_manager._retriever_lock:
            chunks = retriever.invoke(query)
        logger.debug(f"Retrieved {len(chunks)} chunks from retriever")

        # 2. Rerank (包含时间加权，reranker_lock 在 _rank_chunks 内部使用)
        ranked_bundle_ids = self._rank_chunks(chunks, query, query_time, retriever)
        logger.debug(f"Ranked {len(ranked_bundle_ids)} bundles")

        # 3. 选择 top chunks
        selected_chunks = self._select_top_chunks(chunks, ranked_bundle_ids)
        logger.info(f"Selected {len(selected_chunks)} chunks after ranking")

        # 4. 格式化为 LLM 可用的 context
        rag_context = self._format_context(selected_chunks)

        # 5. 提取时间信息
        time_info_list = [chunk['metadata'].get('date_published', 'N/A')
                         for chunk in selected_chunks]

        return rag_context, selected_chunks, time_info_list

    def _rank_chunks(self, chunks: List[Dict], query: str,
                     query_time: datetime, retriever) -> List:
        """
        Chunk 排序和 Rerank
        包含 Reranker 评分 + 时间加权 + 相似度去重

        Args:
            chunks: 待排序的 chunk 列表
            query: 查询问题
            query_time: 查询时间
            retriever: Retriever 实例 (用于计算相似度)

        Returns:
            ranked_bundle_ids: 排序后的 bundle ID 列表
        """
        # 构建 bundle_map
        bundle_map = {}
        for idx, chunk in enumerate(chunks):
            bundle_map.setdefault(chunk['bundle_id'], []).append(idx)

        # Reranker 评分
        pairs = [[query, chunk['page_content']] for chunk in chunks]

        with self.reranker_lock, torch.no_grad():
            reranker_scores = self.reranker.compute_score(pairs, batch_size=16)
            reranker_scores = torch.tensor(reranker_scores)

        # 时间加权
        time_scores = []
        for chunk in chunks:
            date_published = chunk['metadata']['date_published']
            score = abs((query_time - datetime.strptime(date_published, "%Y-%m-%d")).days)
            score = max(0, 1 - score / 365)
            time_scores.append(score)

        time_scores = torch.tensor(time_scores)
        final_scores = reranker_scores + time_scores

        # 排序
        ranked_indices = torch.argsort(final_scores, descending=True).tolist()

        # 选择 top bundles (去重)
        selected_bundle_ids = []
        current_size = 0
        chunk_content_list = [chunk['page_content'] for chunk in chunks]

        # 计算相似度矩阵 (需要使用 embedding，加锁保护)
        with self.rag_manager._retriever_lock:
            similarity_mtx = retriever.compute_similarity_mtx(chunk_content_list)

        for idx in ranked_indices:
            bundle_id = chunks[idx]['bundle_id']
            bundle = bundle_map[bundle_id]

            # 如果 bundle 已选择 或 超过 top_k 限制,跳过
            if bundle_id in selected_bundle_ids or current_size + len(bundle) > self.top_k:
                continue

            # 去除相似 chunk
            if selected_bundle_ids and torch.any(similarity_mtx[idx, selected_bundle_ids] > self.similarity_threshold):
                logger.debug(f"Skipping chunk {idx} due to high similarity")
                continue

            selected_bundle_ids.append(bundle_id)
            current_size += len(bundle)

        # 反转顺序 (保持文档原始顺序)
        return selected_bundle_ids[::-1]

    def _select_top_chunks(self, chunks: List[Dict], ranked_bundle_ids: List) -> List[Dict]:
        """
        根据 ranked bundle IDs 选择 chunks

        Args:
            chunks: 全部 chunk 列表
            ranked_bundle_ids: 排序后的 bundle ID 列表

        Returns:
            selected_chunks: 选中的 chunk 列表
        """
        selected_chunks = []

        for bundle_id in ranked_bundle_ids:
            bundle_chunks = [chunk for chunk in chunks if chunk['bundle_id'] == bundle_id]

            # 过滤掉内容太短的 bundle
            page_content = " ".join(chunk['page_content'] for chunk in bundle_chunks)
            if len(page_content) < 50:
                logger.debug(f"Skipping bundle {bundle_id} due to short content")
                continue

            selected_chunks.extend(bundle_chunks)

        # 按 global_id 排序,保持文档顺序
        selected_chunks = sorted(selected_chunks, key=lambda x: x['metadata']['global_id'])

        return selected_chunks

    def _format_context(self, chunks: List[Dict]) -> str:
        """
        格式化为 LLM 可读的上下文

        Args:
            chunks: Chunk 列表

        Returns:
            formatted_context: 格式化的上下文字符串
        """
        separator = "\n" + "-" * 60 + "\n"
        formatted_chunks = []

        for chunk in chunks:
            formatted_chunk = (
                f"Date Published: {chunk['metadata'].get('date_published', 'N/A')}; "
                f"Chunk Source: {chunk['metadata']['doc_id']}; "
                f"Chunk Content: {chunk['page_content']}"
            )
            formatted_chunks.append(formatted_chunk)

        return separator.join(formatted_chunks)
