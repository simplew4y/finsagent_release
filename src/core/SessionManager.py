"""
SessionManager - 会话管理器

职责:
- 管理单个会话的 chat_history
- 提供 LLM Client
- 加载 Tools Schema
"""

import os
import json
import logging
from typing import List, Dict

import openai

logger = logging.getLogger(__name__)


class SessionManager:
    """会话管理器,负责会话级状态管理和 LLM 客户端"""

    def __init__(self, session_id: str, config: Dict):
        """
        初始化 SessionManager

        Args:
            session_id: 会话 ID
            config: 配置字典
        """
        self.session_id = session_id
        self.config = config

        # LLM Client
        self.llm = openai.OpenAI(
            api_key=config.get('llm_api_key', 'EMPTY'),
            base_url=config.get('llm_base_url')
        )
        self.async_llm = openai.AsyncOpenAI(
            api_key=config.get('llm_api_key', 'EMPTY'),
            base_url=config.get('llm_base_url')
        )
        self.model_name = config.get('llm_model_name')

        # 状态管理
        self.chat_history: List[Dict] = []  # [{"role": "user/assistant", "content": "..."}]
        self.history_limit = 20

        # Tools Schema
        self.tools_schema = self._load_tools_schema()

        logger.info(f"SessionManager initialized for session {session_id}")

    def add_to_chat_history(self, role: str, content: str):
        """
        添加消息到对话历史

        Args:
            role: user 或 assistant
            content: 消息内容
        """
        self.chat_history.append({"role": role, "content": content})

        # 限制历史长度
        if len(self.chat_history) > self.history_limit:
            self.chat_history.pop(0)

        logger.debug(f"[Session {self.session_id}] Chat history updated, size: {len(self.chat_history)}")

    def get_chat_history_string(self) -> str:
        """
        格式化 chat_history 为字符串 (用于 prompt)

        Returns:
            chat_history_str: 格式化的对话历史
        """
        return "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.chat_history
        ])

    def call_llm(self, messages: List[Dict], temperature: float = 0,
                 stream: bool = False, **kwargs):
        """
        统一的 LLM 调用接口 (同步)

        Args:
            messages: 消息列表
            temperature: 温度参数
            stream: 是否流式输出
            **kwargs: 其他参数

        Returns:
            response: LLM 响应
        """
        return self.llm.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            stream=stream,
            **kwargs
        )

    async def call_llm_async(self, messages: List[Dict], temperature: float = 0,
                            stream: bool = False, **kwargs):
        """
        统一的 LLM 调用接口 (异步)

        Args:
            messages: 消息列表
            temperature: 温度参数
            stream: 是否流式输出
            **kwargs: 其他参数

        Returns:
            response: LLM 响应
        """
        return await self.async_llm.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            stream=stream,
            **kwargs
        )

    def _load_tools_schema(self) -> List[Dict]:
        """
        加载工具 schema

        Returns:
            tools_schema: 工具 schema 列表
        """
        # tools_schema.json 在 utils 目录下
        tools_schema_path = os.path.join(os.path.dirname(__file__), "..", "utils", "tools_schema.json")
        try:
            with open(tools_schema_path, "r", encoding="utf-8") as f:
                tools_schema = json.load(f)
                logger.info(f"Loaded {len(tools_schema)} tools from schema")
                return tools_schema
        except Exception as e:
            logger.error(f"Failed to load tools_schema.json from {tools_schema_path}: {e}")
            return []

    def __del__(self):
        """清理资源"""
        try:
            logger.info(f"SessionManager cleanup for session {self.session_id}")
            self.chat_history.clear()
        except Exception as e:
            logger.error(f"Error during SessionManager cleanup: {str(e)}")
