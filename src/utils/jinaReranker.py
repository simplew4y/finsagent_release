"""
Jina Reranker - 封装 Jina AI Rerank API
提供与 FlagLLMReranker 相同的 compute_score(pairs) 接口，
使 RAG.py 无需改动即可切换 reranker。
"""

import logging
import requests
from typing import List

logger = logging.getLogger(__name__)


class JinaReranker:
    """
    调用 Jina AI /v1/rerank 接口进行重排序。
    接口兼容 FlagLLMReranker.compute_score(pairs)。
    """

    def __init__(self, api_key: str, model: str = "jina-reranker-v3"):
        self.api_key = api_key
        self.model = model
        self.url = "https://api.jina.ai/v1/rerank"
        logger.info(f"JinaReranker initialized with model={model}")

    def compute_score(self, pairs: List[List[str]], batch_size: int = 16) -> List[float]:
        """
        Args:
            pairs: [[query, doc], [query, doc], ...]  所有 query 相同
            batch_size: 忽略（API 一次调用完成）

        Returns:
            scores: 与 pairs 顺序对应的 float 列表
        """
        if not pairs:
            return []

        query = pairs[0][0]
        documents = [p[1] for p in pairs]

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        resp = requests.post(self.url, json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        # API 返回的 results 按 relevance_score 降序，index 对应原始文档位置
        scores = [0.0] * len(documents)
        for item in data.get("results", []):
            scores[item["index"]] = float(item["relevance_score"])

        return scores
