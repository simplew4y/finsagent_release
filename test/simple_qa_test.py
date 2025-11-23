#!/usr/bin/env python3
"""
简单的 Agentic RAG QA 测试
"""

import os
import sys
import yaml
import logging

# 添加 src 目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# 设置日志
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./logs/吉利汽车在电动化转型中极氪对其财务表现和估值带来了哪些协同效应和潜在风险.log'),  # 写入文件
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

    try:
        # 导入必要模块
        from core.ChatService import ChatService
        from core.RAGManager import RAGManager

        logger.info("正在初始化 RAG Manager...")
        rag_manager = RAGManager(config, collections={'zeekr': 10})

        logger.info("正在初始化 Chat Service...")
        chat_service = ChatService(
            config=config,
            rag_manager=rag_manager,
            rerank_topk=5
        )

        # 测试问题
        # test_question = "极氪2023年第2季度和第三季度分别的研发费用"
        test_question = "吉利汽车在电动化转型中，极氪对其财务表现和估值带来了哪些协同效应和潜在风险?"
        session_id = "simple_test_session"

        logger.info(f"开始测试问题: {test_question}")
        logger.info("="*60)

        # 使用 Agentic RAG 生成答案
        answer, rewritten, qa_history = chat_service.generate_response_agentic(
            question=test_question,
            session_id=session_id
        )

        # 输出结果
        logger.info("="*60)
        logger.info("测试结果:")
        logger.info(f"原始问题: {test_question}")
        logger.info(f"最终答案: {answer}")
        logger.info(f"重写后的问题: {rewritten}")
        logger.info(f"QA历史: {qa_history}")

        print("\n" + "="*60)
        print("🎉 Agentic RAG 测试完成!")
        print("="*60)
        print(f"问题: {test_question}")
        print(f"答案: {answer}")
        print("="*60)
        
    except Exception as e:
        logger.error(f"测试执行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 开始 Agentic RAG 简单测试...")
    simple_qa_test()
