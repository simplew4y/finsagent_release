#!/usr/bin/env python3
"""
简单的 Agentic RAG 测试脚本
"""

import os
import sys
import logging

# 添加 src 目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_agentic_rag():
    """测试 Agentic RAG 功能"""

    try:
        # 导入必要的模块
        from core.ChatService import ChatService
        from core.RAGManager import RAGManager

        # 创建一个简化的配置用于测试
        test_config = {
            'llm_base_url': 'http://localhost:8000/v1',  # 请根据实际情况修改
            'llm_model_name': 'gpt-3.5-turbo',
            'llm_api_key': 'test-key',
            'rerank_model': 'BAAI/bge-reranker-large',
            'frequent_qa_directory': './data/frequent_qa',
            'qa_table_directory': './data/qa_table',
            'qa_table_persist_directory': './data/qa_persist'
        }

        # 创建一个简化的 RAGManager (这里需要根据实际情况调整)
        class MockRAGManager:
            def __init__(self):
                self._retrievers = [MockRetriever()]

        class MockRetriever:
            def invoke(self, query, hypo_chunks):
                # 返回模拟的检索结果
                return [
                    {
                        'page_content': f'这是关于 "{query}" 的模拟检索内容。',
                        'metadata': {
                            'doc_id': 'test_doc_1',
                            'date_published': '2024-01-01',
                            'global_id': 1
                        },
                        'bundle_id': 'bundle_1'
                    },
                    {
                        'page_content': f'这是关于 "{query}" 的第二条模拟检索内容。',
                        'metadata': {
                            'doc_id': 'test_doc_2',
                            'date_published': '2024-01-02',
                            'global_id': 2
                        },
                        'bundle_id': 'bundle_2'
                    }
                ]

        logger.info("正在初始化 RAG Manager...")
        rag_manager = MockRAGManager()

        logger.info("正在初始化 Chat Service...")
        chat_service = ChatService(
            config=test_config,
            rag_manager=rag_manager,
            rerank_topk=5
        )

        # 测试问题
        test_questions = [
            "2024年第四季度的销量是多少？",
            "公司的财务状况如何？",
            "2024年Q4销量比Q3增加了多少？"  # 这个问题需要拆解
        ]

        session_id = "test_session_001"

        for i, question in enumerate(test_questions, 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"测试问题 {i}: {question}")
            logger.info(f"{'='*50}")

            try:
                # 使用 Agentic RAG
                answer, rag_context, rag_info, rewritten, hypo_chunks, retrieved_content, qa_history = chat_service.generate_response_agentic(
                    question=question,
                    session_id=session_id
                )

                logger.info(f"答案: {answer}")
                logger.info(f"QA历史: {qa_history}")

            except Exception as e:
                logger.error(f"测试问题 {i} 失败: {str(e)}")
                continue

        logger.info("\n测试完成！")

    except ImportError as e:
        logger.error(f"导入模块失败: {str(e)}")
        logger.error("请确保所有依赖都已正确安装")
    except Exception as e:
        logger.error(f"测试失败: {str(e)}")

if __name__ == "__main__":
    print("开始测试 Agentic RAG...")
    test_agentic_rag()