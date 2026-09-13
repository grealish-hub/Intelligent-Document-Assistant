"""模型初始化适配层。

本项目的其余代码只会调用本模块的两个函数，因而可以自由替换
OpenRouter、其他 OpenAI 兼容服务或本地模型，而无需改动 RAG / LangGraph 逻辑。
"""

import os

from langchain_openai import OpenAIEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from dotenv import load_dotenv

load_dotenv(override=True)


def get_chat_model() -> BaseChatModel:
    """返回已配置好的 LangChain 对话模型。

    Returns:
        BaseChatModel: 配置好的对话模型实例

    Raises:
        ValueError: 当必需的环境变量未设置时
        Exception: 当模型初始化失败时
    """
    # api_key = os.getenv("OPENROUTER_API_KEY")
    # base_url = os.getenv("OPENROUTER_BASE_URL")

    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL")

    if not api_key or not base_url:
        raise ValueError("请在 .env 中配置 OPENROUTER_API_KEY 和 OPENROUTER_BASE_URL")

    try:
        chat_model = init_chat_model(
            # model="nvidia/nemotron-3-ultra-550b-a55b:free",
            # model_provider="openrouter",
            model="deepseek:deepseek-flash",
            api_key=api_key,
            base_url=base_url,
            timeout=30,
            max_retries=0,
        )
        return chat_model

    except Exception as e:
        raise RuntimeError(f"对话模型初始化失败:{e}") from e


def get_embeddings() -> Embeddings:
    """返回已配置好的 Embedding 模型。

    Returns:
        Embeddings: 配置好的Embedding 模型实例

    Raises:
        ValueError: 当必需的环境变量未设置时
        Exception: 当模型初始化失败时
    """

    base_url = os.getenv("SILICONFLOW_BASE_URL")
    api_key = os.getenv("SILICONFLOW_API_KEY")

    if not base_url or not api_key:
        raise ValueError("请在 .env 中配置 SILICONFLOW_BASE_URL 和 SILICONFLOW_API_KEY")
    try:
        embedding_model = OpenAIEmbeddings(
            model="BAAI/bge-m3",  # 免费模型 ID: BAAI/bge-m3
            base_url=base_url,
            api_key=api_key,  # type: ignore
            # 不让 OpenAI 客户端使用 tiktoken 做本地 token 长度检查和自动拆分，而是把已经由项目切分器处理好的块直接发送给 SiliconFlow
            check_embedding_ctx_length=False,
        )
        return embedding_model

    except Exception as e:
        raise RuntimeError(f"Embedding 模型初始化失败:{e}") from e
