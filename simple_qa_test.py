#!/usr/bin/env python3
"""
简单的 Agentic RAG QA 测试
"""

import os
import sys
import yaml
import logging
import asyncio
import time

# 添加 src 目录到 Python 路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./pe_logs/simple_qa_test.log'),  # 写入文件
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

async def simple_qa_test():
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

        # 测试问题列表
        test_questions = [
            # "吉利为什么要私有化极氪",
            # "极氪2023年第2季度和第三季度分别的研发费用",
            # "极氪管理团队在豪华车市场的经验有哪些？",
            "极氪目前 500000 亿美元的估值是否合理？"
        ]

        session_id = "simple_test_session"

        # 测试模式 (默认 planning)
        mode = "quick"  # 切换 "quick" / "planning"
        logger.info(f"使用模式: {mode.upper()}")

        # 测试每个问题
        for i, test_question in enumerate(test_questions, 1):
            logger.info("="*60)
            logger.info(f"测试问题 {i}/{len(test_questions)}: {test_question}")
            logger.info("="*60)

            # 开始计时
            start_time = time.time()

            # 调用重构后的接口，传入模式
            answer, chat_history = await chat_service.generate_response_async(
                question=test_question,
                session_id=session_id,
                mode=mode
            )

            # 结束计时
            end_time = time.time()
            elapsed_time = end_time - start_time

            # 输出结果
            logger.info("="*60)
            logger.info("测试结果:")
            logger.info(f"模式: {mode.upper()}")
            logger.info(f"原始问题: {test_question}")
            logger.info(f"最终答案: {answer}")
            logger.info(f"耗时: {elapsed_time:.2f} 秒")
            logger.info(f"对话历史长度: {len(chat_history.split(chr(10)))}")
            logger.info("="*60)

            print("\n" + "="*60)
            print(f"🎉 测试问题 {i} 完成! (耗时: {elapsed_time:.2f}s)")
            print("="*60)
            print(f"模式: {mode.upper()}")
            print(f"问题: {test_question}")
            print(f"答案: {answer}")
            print("="*60 + "\n")

        print("\n" + "="*60)
        print("✅ 所有测试完成!")
        print("="*60)

    except Exception as e:
        logger.error(f"测试执行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 开始 Agentic RAG 简单测试...")
    asyncio.run(simple_qa_test())
