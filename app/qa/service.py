"""面向界面和命令行的文档问答应用服务。"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from app.memory import MemoryStore, WorkingMemory
from app.retrieval.retrievers.base import DocumentRetriever
from app.qa.workflow import build_rag_graph


@dataclass(frozen=True, slots=True)
class AnswerCitation:
    """一次问答结果中供调用方展示的引用信息。"""

    source_file: str
    section_path: str
    chunk_index: int


@dataclass(frozen=True, slots=True)
class QuestionAnswerResult:
    """应用服务完成一次问答后返回的稳定结果。"""

    question: str
    answer: str
    citations: tuple[AnswerCitation, ...]
    episode_id: int | None


class QuestionAnswerService:
    """组合问答工作流，并向上层提供简洁的调用接口。

    该类不实现检索、提示词或记忆写入规则；这些职责仍分别属于
    检索器和 ``workflow``。它只负责在服务创建时组装一次图，
    在每次提问时校验输入、执行图并转换输出边界。
    """

    def __init__(
        self,
        retriever: DocumentRetriever,
        chat_model: BaseChatModel,
        *,
        retrieve_k: int = 5,
        max_context_characters: int = 6000,
        memory_store: MemoryStore | None = None,
        working_memory: WorkingMemory | None = None,
        memory_max_turns: int = 3,
        memory_max_characters: int = 1500,
        semantic_memory_store: MemoryStore | None = None,
        semantic_memory_max_concepts: int = 3,
        semantic_memory_max_characters: int = 1500,
        consolidated_memory_store: MemoryStore | None = None,
        consolidated_memory_max_records: int = 3,
        consolidated_memory_max_characters: int = 1500,
    ) -> None:
        """创建问答服务并编译一次可复用的 LangGraph。

        若传入 ``memory_store``，调用方应先调用 ``initialize()``，
        以显式完成 SQLite 建表；这避免构造服务时产生隐藏的写入操作。
        """
        self._working_memory = working_memory
        self._graph = build_rag_graph(
            retriever,
            chat_model,
            retrieve_k=retrieve_k,
            max_context_characters=max_context_characters,
            memory_store=memory_store,
            working_memory=working_memory,
            memory_max_turns=memory_max_turns,
            memory_max_characters=memory_max_characters,
            semantic_memory_store=semantic_memory_store,
            semantic_memory_max_concepts=semantic_memory_max_concepts,
            semantic_memory_max_characters=semantic_memory_max_characters,
            consolidated_memory_store=consolidated_memory_store,
            consolidated_memory_max_records=consolidated_memory_max_records,
            consolidated_memory_max_characters=consolidated_memory_max_characters,
        )

    def ask(self, question: str) -> QuestionAnswerResult:
        """执行一次完整的检索、生成和可选记忆保存。"""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question 必须是非空字符串。")

        normalized_question = question.strip()
        state = self._graph.invoke({"question": normalized_question})
        citations = tuple(
            AnswerCitation(
                source_file=citation["source_file"],
                section_path=citation["section_path"],
                chunk_index=citation["chunk_index"],
            )
            for citation in state["citations"]
        )
        episode_id = state.get("episode_id")

        if episode_id is not None and type(episode_id) is not int:
            raise TypeError("工作流返回的 episode_id 必须是整数或 None。")

        return QuestionAnswerResult(
            question=normalized_question,
            answer=state["answer"],
            citations=citations,
            episode_id=episode_id,
        )

    def clear_session(self) -> None:
        """清空当前实例的工作记忆，不删除 SQLite 中的情景记忆。"""
        if self._working_memory is not None:
            self._working_memory.clear()
