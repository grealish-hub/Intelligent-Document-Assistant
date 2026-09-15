"""将真实基础设施组装为可供上层调用的问答应用服务。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.memory import MemoryStore, WorkingMemory
from app.models import get_chat_model, get_embeddings
from app.question_service import QuestionAnswerService
from app.rag import DocumentRAG


@dataclass(frozen=True, slots=True)
class QuestionAnswerAppConfig:
    """创建一个真实问答服务所需的运行配置。

    Attributes:
        persist_directory: Chroma 向量库的本地持久化目录。
        collection_name: 要检索的 Chroma 集合名称。
        memory_database_path: 情景记忆和学习记录共用的 SQLite 文件路径。
        retrieve_k: 单次检索返回的文本块数量。
        max_context_characters: 发送给聊天模型的资料字符上限。
        working_memory_max_turns: 当前会话内最多保存的问答轮数。
        memory_max_turns: 单次生成最多读取的历史问答轮数。
        memory_max_characters: 历史问答写入提示词的字符上限。
    """

    persist_directory: str = "data/chroma"
    collection_name: str = "learning_documents"
    memory_database_path: Path = Path("data/memory/learning.db")
    retrieve_k: int = 5
    max_context_characters: int = 6000
    working_memory_max_turns: int = 5
    memory_max_turns: int = 3
    memory_max_characters: int = 1500


def create_question_answer_service(
    config: QuestionAnswerAppConfig | None = None,
) -> QuestionAnswerService:
    """创建连接真实模型、Chroma、SQLite 和当前会话记忆的问答服务。

    Args:
        config: 运行配置；省略时使用项目默认的 Chroma 集合和 SQLite 路径。

    Returns:
        QuestionAnswerService: 已可直接调用 ``ask()`` 的单会话问答服务。

    Raises:
        TypeError: ``config`` 类型不正确时抛出。
        ValueError: 模型配置、工作记忆容量或工作流参数无效时抛出。
        OSError: SQLite 目录无法创建时抛出。
        Exception: 底层模型、向量库或 SQLite 初始化失败时向上抛出。
    """
    if config is None:
        config = QuestionAnswerAppConfig()
    if not isinstance(config, QuestionAnswerAppConfig):
        raise TypeError("config 必须是 QuestionAnswerAppConfig 或 None。")

    # SQLite 初始化在这里显式完成，而不是隐藏在 QuestionAnswerService 构造函数中。
    memory_store = MemoryStore(config.memory_database_path)
    memory_store.initialize()

    rag = DocumentRAG(
        get_embeddings(),
        persist_directory=config.persist_directory,
        collection_name=config.collection_name,
    )
    working_memory = WorkingMemory(max_turns=config.working_memory_max_turns)

    return QuestionAnswerService(
        rag,
        get_chat_model(),
        retrieve_k=config.retrieve_k,
        max_context_characters=config.max_context_characters,
        memory_store=memory_store,
        working_memory=working_memory,
        memory_max_turns=config.memory_max_turns,
        memory_max_characters=config.memory_max_characters,
    )
