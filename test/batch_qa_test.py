#!/usr/bin/env python3
"""
简单的 Agentic RAG QA 测试
"""

import os
import sys
import yaml
import logging
import json

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# 设置日志
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./logs/full_qa_test_20251117.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

OUTPUT_FILENAME = "./results/agent_answer.json"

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

    test_results: List[Dict[str, Any]] = []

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

        # 加载问题列表
        with open("/root/autodl-tmp/dir_whw/FinSagent/test/question_zeekr_gt.json", 'r', encoding='utf-8') as f:
            questions = json.load(f)
        logger.info(f"加载了 {len(questions)} 个问题")

        # 批量测试
        for i, q in enumerate(questions):
            test_question = q['original_question']
            session_id = f"test_session_{i}"

            logger.info(f"\n{'='*60}")
            logger.info(f"[{i}/{len(questions)}] 测试问题: {test_question}")
            logger.info("="*60)

            # 使用 Agentic RAG 生成答案
            answer, rewritten, qa_history = chat_service.generate_response_agentic(
                question=test_question,
                session_id=session_id
            )

            test_results.append({
                "id": i,
                "question": test_question,
                "answer": answer,
            })

        logger.info(f"\n🎉 完成 {len(questions)} 个问题的测试!")
        logger.info(f"\n正在保存测试结果到文件: {OUTPUT_FILENAME}...")
        with open(OUTPUT_FILENAME, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, ensure_ascii=False, indent=4)
        logger.info(f"✅ 结果已成功保存到 {OUTPUT_FILENAME}")
        
    except Exception as e:
        logger.error(f"测试执行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 开始 Agentic RAG 批量测试...")
    simple_qa_test()