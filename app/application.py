"""将真实基础设施组装为可供上层调用的问答应用服务。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.memory import MemoryStore, WorkingMemory
from app.models import get_chat_model, get_embeddings
from app.documents import DocumentIndexingService, DocumentProcessor, MarkdownChunkConfig
from app.learning import LearningService
from app.qa.service import QuestionAnswerService
from app.retrieval.retrievers import (
    ChineseBM25Retriever,
    ChromaVectorRetriever,
    DocumentRetriever,
    HybridRRFRetriever,
)

QuestionRetrieverMode = Literal["vector", "bm25", "hybrid"]


class EmptyDocumentCollectionError(ValueError):
    """所选集合没有可供问答的文本块。"""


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
        retriever_mode: 问答工作流使用的检索器：向量、BM25 或双路 RRF。
        use_semantic_memory: 是否读取用户保存的概念辅助理解问题。
        semantic_memory_max_concepts: 单次生成最多读取的最近概念数量。
        semantic_memory_max_characters: 概念辅助上下文的字符上限。
        use_consolidated_memory: 是否读取用户确认保存的整合摘要辅助理解问题。
        consolidated_memory_max_records: 单次生成最多读取的整合摘要数量。
        consolidated_memory_max_characters: 整合摘要辅助上下文的字符上限。
    """

    persist_directory: str = "data/chroma"
    collection_name: str = "learning_documents"
    memory_database_path: Path = Path("data/memory/learning.db")
    retrieve_k: int = 5
    max_context_characters: int = 6000
    working_memory_max_turns: int = 5
    memory_max_turns: int = 3
    memory_max_characters: int = 1500
    retriever_mode: QuestionRetrieverMode = "vector"
    use_semantic_memory: bool = False
    semantic_memory_max_concepts: int = 3
    semantic_memory_max_characters: int = 1500
    use_consolidated_memory: bool = False
    consolidated_memory_max_records: int = 3
    consolidated_memory_max_characters: int = 1500


@dataclass(frozen=True, slots=True)
class DocumentIndexingAppConfig:
    """创建真实文档索引服务所需的基础设施配置。

    ``chunk_size`` 和 ``chunk_overlap`` 只影响本次新建索引时的文本切分；
    已写入 Chroma 的历史文本块不会被自动修改。
    """

    persist_directory: str = "data/chroma"
    collection_name: str = "learning_documents"
    memory_database_path: Path = Path("data/memory/learning.db")
    chunk_size: int = 1000
    chunk_overlap: int = 150


@dataclass(frozen=True, slots=True)
class LearningAppConfig:
    """创建学习支持服务所需的持久化配置。"""

    memory_database_path: Path = Path("data/memory/learning.db")


def create_learning_service(
    config: LearningAppConfig | None = None,
) -> LearningService:
    """创建并初始化供 Web/CLI 共用的学习支持服务。"""
    if config is None:
        config = LearningAppConfig()
    if not isinstance(config, LearningAppConfig):
        raise TypeError("config 必须是 LearningAppConfig 或 None。")
    service = LearningService(MemoryStore(config.memory_database_path))
    service.initialize()
    return service


def create_learning_consolidation_service(
    config: LearningAppConfig | None = None,
) -> LearningService:
    """仅在用户请求整合草稿时创建聊天模型，普通学习中心读取不依赖模型。"""
    if config is None:
        config = LearningAppConfig()
    if not isinstance(config, LearningAppConfig):
        raise TypeError("config 必须是 LearningAppConfig 或 None。")
    service = LearningService(
        MemoryStore(config.memory_database_path),
        consolidation_model=get_chat_model(),
    )
    service.initialize()
    return service


def create_document_indexing_service(
    config: DocumentIndexingAppConfig | None = None,
) -> DocumentIndexingService:
    """创建连接真实 Embedding、Chroma 与 SQLite 的 Markdown 索引服务。"""
    if config is None:
        config = DocumentIndexingAppConfig()
    if not isinstance(config, DocumentIndexingAppConfig):
        raise TypeError("config 必须是 DocumentIndexingAppConfig 或 None。")

    learning_service = create_learning_service(
        LearningAppConfig(config.memory_database_path)
    )
    vector_retriever = ChromaVectorRetriever(
        get_embeddings(),
        persist_directory=config.persist_directory,
        collection_name=config.collection_name,
    )
    processor = DocumentProcessor(
        chunk_config=MarkdownChunkConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    )
    return DocumentIndexingService(processor, vector_retriever, learning_service)


def list_document_collection_names(
    persist_directory: str | Path = "data/chroma",
) -> list[str]:
    """读取已有集合名，供界面选择；不初始化 Embedding 或创建集合。"""
    return ChromaVectorRetriever.list_collection_names(persist_directory)


def create_question_answer_retriever(
    config: QuestionAnswerAppConfig,
) -> DocumentRetriever:
    """按问答配置创建向量、BM25 或双路 RRF 检索器。

    三种实现都遵守 ``DocumentRetriever``，因此上层工作流不需要了解检索模式。
    BM25 与混合模式只读加载现有 Chroma 文本块；它们不会重新切分、向量化或写入集合。
    """
    if not isinstance(config, QuestionAnswerAppConfig):
        raise TypeError("config 必须是 QuestionAnswerAppConfig。")
    if config.retriever_mode not in ("vector", "bm25", "hybrid"):
        raise ValueError("retriever_mode 必须是 vector、bm25 或 hybrid。")
    vector_retriever = ChromaVectorRetriever(
        get_embeddings(),
        persist_directory=config.persist_directory,
        collection_name=config.collection_name,
    )
    if config.retriever_mode == "vector":
        return vector_retriever

    chunks = vector_retriever.load_indexed_chunks()
    if not chunks:
        raise EmptyDocumentCollectionError("所选集合没有文档，请先在文档库完成索引。")
    bm25_retriever = ChineseBM25Retriever(chunks)
    if config.retriever_mode == "bm25":
        return bm25_retriever

    return HybridRRFRetriever(vector_retriever, bm25_retriever)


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
    if config.retriever_mode not in ("vector", "bm25", "hybrid"):
        raise ValueError("retriever_mode 必须是 vector、bm25 或 hybrid。")
    if type(config.use_semantic_memory) is not bool:
        raise TypeError("use_semantic_memory 必须是布尔值。")
    if type(config.use_consolidated_memory) is not bool:
        raise TypeError("use_consolidated_memory 必须是布尔值。")
    for field_name in (
        "consolidated_memory_max_records",
        "consolidated_memory_max_characters",
    ):
        value = getattr(config, field_name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{field_name} 必须是正整数。")
    if (
        type(config.semantic_memory_max_concepts) is not int
        or config.semantic_memory_max_concepts < 1
    ):
        raise ValueError("semantic_memory_max_concepts 必须是正整数。")
    if (
        type(config.semantic_memory_max_characters) is not int
        or config.semantic_memory_max_characters < 1
    ):
        raise ValueError("semantic_memory_max_characters 必须是正整数。")

    # SQLite 初始化在这里显式完成，而不是隐藏在 QuestionAnswerService 构造函数中。
    memory_store = MemoryStore(config.memory_database_path)
    memory_store.initialize()

    retriever = create_question_answer_retriever(config)
    working_memory = WorkingMemory(max_turns=config.working_memory_max_turns)

    return QuestionAnswerService(
        retriever,
        get_chat_model(),
        retrieve_k=config.retrieve_k,
        max_context_characters=config.max_context_characters,
        memory_store=memory_store,
        working_memory=working_memory,
        memory_max_turns=config.memory_max_turns,
        memory_max_characters=config.memory_max_characters,
        semantic_memory_store=memory_store if config.use_semantic_memory else None,
        semantic_memory_max_concepts=config.semantic_memory_max_concepts,
        semantic_memory_max_characters=config.semantic_memory_max_characters,
        consolidated_memory_store=(
            memory_store if config.use_consolidated_memory else None
        ),
        consolidated_memory_max_records=config.consolidated_memory_max_records,
        consolidated_memory_max_characters=config.consolidated_memory_max_characters,
    )
