"""
FastAPI 部署应用
提供 ChatService 的 HTTP API 接口
"""

import os
import sys
import yaml
import logging
import json
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from fastapi.staticfiles import StaticFiles

# 添加 src 目录到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from core.ChatService import ChatService
from core.RAGManager import RAGManager

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/root/autodl-tmp/dir_whw/FinSagent/api_logs/api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 全局变量
chat_service: Optional[ChatService] = None


def load_config():
    """加载配置文件"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'production.yaml')
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"加载配置文件失败: {e}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global chat_service

    logger.info("🚀 启动 FastAPI 应用...")

    try:
        # 加载配置
        config = load_config()

        # 初始化 RAG Manager
        logger.info("正在初始化 RAG Manager...")
        rag_manager = RAGManager(config, collections={'zeekr': 10})

        # 初始化 Chat Service
        logger.info("正在初始化 Chat Service...")
        chat_service = ChatService(
            config=config,
            rag_manager=rag_manager,
            rerank_topk=5,
            session_timeout=1800  # 30分钟
        )

        logger.info("✅ Chat Service 初始化完成")

        yield

    except Exception as e:
        logger.error(f"❌ 启动失败: {e}")
        raise
    finally:
        logger.info("🛑 关闭 FastAPI 应用...")
        # 清理资源
        if chat_service:
            del chat_service


# 创建 FastAPI 应用
app = FastAPI(
    title="FinSagent API",
    description="Financial Agent RAG API",
    version="1.0.0",
    lifespan=lifespan
)

# 配置 CORS（允许浏览器跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 请求/响应模型
class ChatRequest(BaseModel):
    """聊天请求"""
    question: str
    session_id: str = "default"
    mode: str = "quick"  # "quick" 或 "planning"

    class Config:
        json_schema_extra = {
            "example": {
                "question": "极氪2023年的研发费用是多少？",
                "session_id": "user_123",
                "mode": "quick"
            }
        }


class ChatResponse(BaseModel):
    """聊天响应"""
    answer: str
    session_id: str
    mode: str

    class Config:
        json_schema_extra = {
            "example": {
                "answer": "根据检索到的信息...",
                "session_id": "user_123",
                "mode": "quick"
            }
        }


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    message: str


# API 路由
# 注意：不要定义 @app.get("/")，否则会覆盖前端静态文件
# 使用 /health 作为健康检查端点

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    if chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service not initialized")

    return HealthResponse(
        status="healthy",
        message="Chat service is ready"
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    聊天接口

    支持两种模式:
    - quick: 快速模式，简单拆解问题，快速检索
    - planning: 规划模式，深度思考，多角度分析
    """
    if chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service not initialized")

    # 验证 mode 参数
    if request.mode not in ["quick", "planning"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode: {request.mode}. Must be 'quick' or 'planning'"
        )

    try:
        logger.info(f"收到请求 - Session: {request.session_id}, Mode: {request.mode}, Question: {request.question}")

        # 调用 ChatService
        answer, _ = await chat_service.generate_response_async(
            question=request.question,
            session_id=request.session_id,
            mode=request.mode
        )

        logger.info(f"响应完成 - Session: {request.session_id}")

        return ChatResponse(
            answer=answer,
            session_id=request.session_id,
            mode=request.mode
        )

    except Exception as e:
        logger.error(f"处理请求失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    流式聊天接口 - 实时返回执行流程

    使用 Server-Sent Events (SSE) 格式返回:
    - start: 开始处理
    - planning: 问题分解结果 (sub_queries)
    - retrieval: 检索完成
    - tool_execution: 工具调用结果
    - synthesis: 子问题答案和最终答案
    - validation: 验证结果
    - complete: 处理完成
    - error: 错误信息
    """
    if chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service not initialized")

    if request.mode not in ["quick", "planning"]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode: {request.mode}. Must be 'quick' or 'planning'"
        )

    logger.info(f"收到流式请求 - Session: {request.session_id}, Mode: {request.mode}, Question: {request.question}")

    async def event_generator():
        try:
            async for event in chat_service.generate_response_stream(
                question=request.question,
                session_id=request.session_id,
                mode=request.mode
            ):
                # SSE format: "data: {json}\n\n"
                event_data = json.dumps(event, ensure_ascii=False)
                yield f"data: {event_data}\n\n"
        except Exception as e:
            logger.error(f"流式处理失败: {e}", exc_info=True)
            error_event = json.dumps({"event": "error", "data": {"message": str(e)}}, ensure_ascii=False)
            yield f"data: {error_event}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable nginx buffering
        }
    )


@app.get("/sessions/{session_id}/history")
async def get_history(session_id: str):
    """获取会话历史"""
    if chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service not initialized")

    try:
        session_manager = chat_service.get_or_create_session(session_id)
        history = session_manager.get_chat_history_string()

        return {
            "session_id": session_id,
            "history": history
        }
    except Exception as e:
        logger.error(f"获取历史失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# 挂载前端静态文件（必须在所有 API 路由之后）
# ============================================================
frontend_path = os.path.join(os.path.dirname(__file__), 'frontend')
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
    logger.info(f"✅ 前端静态文件已挂载: {frontend_path}")
else:
    logger.warning(f"⚠️ 前端目录不存在: {frontend_path}")


if __name__ == "__main__":
    import uvicorn

    # 开发模式运行
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
