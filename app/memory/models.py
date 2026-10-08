"""记忆领域的不可变数据对象。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class EpisodeCitation:
    """一次问答实际使用的文档引用快照。"""

    source_file: str
    section_path: str
    chunk_index: int


@dataclass(frozen=True, slots=True)
class QuestionAnswerEpisode:
    """一轮已完成问答形成的情景记忆。"""

    question: str
    answer: str
    citations: tuple[EpisodeCitation, ...]
    created_at: datetime


@dataclass(frozen=True, slots=True)
class EpisodeArchiveRecord:
    """带数据库编号与归档状态的问答记录，供整理和恢复时定位。"""

    episode_id: int
    episode: QuestionAnswerEpisode
    archived_at: datetime | None


@dataclass(frozen=True, slots=True)
class WorkingMemoryTurn:
    """当前会话中一轮不会持久化的轻量问答记忆。"""

    question: str
    answer: str
    citations: tuple[EpisodeCitation, ...]


@dataclass(frozen=True, slots=True)
class SemanticConcept:
    """用户主动沉淀的一条结构化语义概念。"""

    name: str
    summary: str
    user_understanding: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class DocumentPerception:
    """一次文档处理产生的结构化感知结果。"""

    document_id: str
    source_file: str
    file_format: str
    file_size_bytes: int
    structure_mode: str
    table_count: int
    image_count: int
    created_at: datetime


@dataclass(frozen=True, slots=True)
class LearningNote:
    """用户主动记录的学习笔记。"""

    content: str
    document_id: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class LearningProgress:
    """四类已持久化学习记录的数量快照。"""

    document_count: int
    question_count: int
    note_count: int
    concept_count: int


@dataclass(frozen=True, slots=True)
class MemoryMaintenanceRecord:
    """供记忆整理预览使用的只读候选记录。"""

    record_type: str
    record_id: int
    title: str
    preview: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class SavedMemoryConsolidation:
    """用户确认保存的一条整合记忆及其问答来源编号。"""

    consolidation_id: int
    summary: str
    source_episode_ids: tuple[int, ...]
    created_at: datetime
