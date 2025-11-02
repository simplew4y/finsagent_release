#!/usr/bin/env python3
"""
简单的 Agentic RAG QA 测试
"""

import os
import sys
import yaml
import json
import logging

# 添加 src 目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from core.ChatService import ChatService
from core.RAGManager import RAGManager

# 设置日志
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('check_freq_qa_data.log'),  # 写入文件
        logging.StreamHandler()  # 同时输出到控制台
    ]
)
logger = logging.getLogger(__name__)

def load_config():
    """加载配置文件"""
    config_path = os.path.join(os.path.dirname(__file__), 'config', 'production.yaml')
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"加载配置文件失败: {e}")
        return None

def simple_qa_test():
    """简单的QA测试"""

    # 加载配置
    config = load_config()
    if not config:
        logger.error("无法加载配置，退出测试")
        return

    logger.info("正在初始化 RAG Manager...")
    rag_manager = RAGManager(config, collections={'zeekr': 10})

    logger.info("正在初始化 Chat Service...")
    chat_service = ChatService(
        config=config,
        rag_manager=rag_manager,
        rerank_topk=5
    )

    session_id = "batch_test_session"
    
    with open("/root/autodl-tmp/dir_whw/FinSagent/test/question_zeekr_gt.json", 'r', encoding='utf-8') as f:
        qa_pairs = json.load(f)

    for idx, pair in enumerate(qa_pairs):
        try:
            # 测试问题
            test_question = pair["original_question"]

            logger.info("="*60)
            logger.info("="*60)
            logger.info(f"开始测试问题: {test_question}")

            # 使用 Agentic RAG 生成答案
            answer, rag_context, rag_info, rewritten, hypo_chunks, retrieved_content, qa_history = chat_service.generate_response_agentic(
                question=test_question,
                session_id=session_id
            )

            # 输出结果
            logger.info("测试结果:")
            logger.info(f"原始问题: {test_question}")
            logger.info(f"最终答案: {answer}")
            logger.info(f"重写后的问题: {rewritten}")
            logger.info(f"QA历史: {qa_history}")

            print(f"🎉 问题 {idx} 测试完成!")
            print(f"问题: {test_question}")
            print(f"答案: {answer}")
            
        except Exception as e:
            logger.error(f"测试问题 {idx} 执行失败: {e}")
            continue

if __name__ == "__main__":
    print("🚀 开始 Agentic RAG 简单测试...")
    simple_qa_test()