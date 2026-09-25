"""基于已保存学习记录生成可解释的基础学习建议。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Sequence

from app.memory.models import (
    LearningNote,
    LearningProgress,
    QuestionAnswerEpisode,
    SemanticConcept,
)


@dataclass(frozen=True, slots=True)
class LearningSuggestion:
    """一条可展示给用户的学习建议。

    Attributes:
        title: 建议的简短标题。
        reason: 基于当前学习记录得出的原因。
        next_action: 用户可以立刻执行的下一步动作。
    """

    title: str
    reason: str
    next_action: str


@dataclass(frozen=True, slots=True)
class ConceptReviewItem:
    """一项由已保存概念构成的主动复习材料。"""

    name: str
    self_test_question: str
    summary: str
    user_understanding: str


def build_concept_review_items(
    concepts: Sequence[SemanticConcept],
    limit: int = 3,
) -> list[ConceptReviewItem]:
    """将最近概念转换为先复述、再核对的复习清单。

    调用方应传入已按新到旧排序的概念。本函数保留传入顺序，不评价
    用户理解的正确性，也不调用模型生成额外知识。
    """
    if not isinstance(concepts, Sequence) or isinstance(concepts, (str, bytes)): # 排除字符串和字节序列
        raise TypeError("concepts 必须是 SemanticConcept 序列。")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit 必须是正整数。")

    selected_concepts = list(concepts[:limit])
    if not all(isinstance(concept, SemanticConcept) for concept in selected_concepts):
        raise TypeError("concepts 中的元素必须是 SemanticConcept。")

    return [
        ConceptReviewItem(
            name=concept.name,
            self_test_question=(
                f"先不查看对照内容，用自己的话解释“{concept.name}”是什么，"
                "以及它解决什么问题。"
            ),
            summary=concept.summary,
            user_understanding=concept.user_understanding,
        )
        for concept in selected_concepts
    ]


def build_learning_suggestions(
    progress: LearningProgress,
) -> list[LearningSuggestion]:
    """根据基础学习进度识别当前缺失的学习环节。

    本函数只使用已持久化记录的数量，不调用模型，也不评价用户的
    掌握程度。规则的目标是补齐“阅读文档、提出问题、记录笔记、沉淀概念”
    这一最小学习闭环。

    Args:
        progress: 从 ``MemoryStore.get_learning_progress()`` 读取的进度快照。

    Returns:
        list[LearningSuggestion]: 一条或多条按学习流程排列的建议。

    Raises:
        TypeError: `progress` 不是 LearningProgress 时抛出。
    """
    if not isinstance(progress, LearningProgress):
        raise TypeError("progress 必须是 LearningProgress。")

    suggestions: list[LearningSuggestion] = []

    if progress.document_count == 0:
        suggestions.append(
            LearningSuggestion(
                title="先处理一份学习文档",
                reason="当前还没有保存任何文档处理记录。",
                next_action="选择一份 Markdown 或 PDF 文档，完成处理与索引。",
            )
        )
        return suggestions

    if progress.question_count == 0:
        suggestions.append(
            LearningSuggestion(
                title="围绕文档提出第一个问题",
                reason="已有文档记录，但尚未留下问答学习记录。",
                next_action="从当前文档选择一个概念，提出一个具体的理解问题。",
            )
        )
        return suggestions

    if progress.note_count == 0:
        suggestions.append(
            LearningSuggestion(
                title="把理解写成学习笔记",
                reason="已经有问答记录，但还没有主动沉淀笔记。",
                next_action="用自己的话记录一条关键结论，并按需要关联文档。",
            )
        )

    if progress.concept_count == 0:
        suggestions.append(
            LearningSuggestion(
                title="沉淀一个核心概念",
                reason="已经提过问题，但还没有保存结构化概念记忆。",
                next_action="选择一个已问过的概念，写下总结和自己的理解。",
            )
        )

    if suggestions:
        return suggestions

    return [
        LearningSuggestion(
            title="进行一次复习闭环",
            reason="文档、问答、笔记和概念四类基础学习记录都已具备。",
            next_action="选取一条已有笔记或概念，用自己的话复述后再回到文档核对。",
        )
    ]


def write_learning_report(
    output_path: str | Path,
    progress: LearningProgress,
    generated_at: datetime | None = None,
    recent_notes: Sequence[LearningNote] = (),
    recent_episodes: Sequence[QuestionAnswerEpisode] = (),
    recent_concepts: Sequence[SemanticConcept] = (),
    record_limit: int = 5,
) -> Path:
    """将进度、建议和受限的最近学习记录导出为 UTF-8 JSON 报告。

    调用方应传入已经按新到旧读取的记录。函数会再次按 ``record_limit``
    截断每一类记录，避免报告因数据库积累而无限增长。

    Args:
        output_path: 需要写入的 JSON 文件路径；缺失的父目录会自动创建。
        progress: 当前学习进度快照。
        generated_at: 报告生成时间；省略时使用当前 UTC 时间。
        recent_notes: 最近笔记，可选；按新到旧传入。
        recent_episodes: 最近问答情景记忆，可选；按新到旧传入。
        recent_concepts: 最近语义概念，可选；按新到旧传入。
        record_limit: 每类最近记录最多写入报告的数量。

    Returns:
        Path: 已写入的报告路径。

    Raises:
        TypeError: 输入对象类型无效时抛出。
        ValueError: `generated_at` 不含时区或 `record_limit` 无效时抛出。
        OSError: 无法创建目录或写入文件时抛出。
    """
    if not isinstance(progress, LearningProgress):
        raise TypeError("progress 必须是 LearningProgress。")
    if type(record_limit) is not int or record_limit < 1:
        raise ValueError("record_limit 必须是正整数。")

    report_time = datetime.now(timezone.utc) if generated_at is None else generated_at
    if not isinstance(report_time, datetime):
        raise TypeError("generated_at 必须是 datetime 或 None。")
    if report_time.tzinfo is None or report_time.utcoffset() is None:
        raise ValueError("generated_at 必须包含时区。")

    selected_notes = list(recent_notes[:record_limit])
    selected_episodes = list(recent_episodes[:record_limit])
    selected_concepts = list(recent_concepts[:record_limit])
    if not all(isinstance(note, LearningNote) for note in selected_notes):
        raise TypeError("recent_notes 中的元素必须是 LearningNote。")
    if not all(isinstance(episode, QuestionAnswerEpisode) for episode in selected_episodes):
        raise TypeError("recent_episodes 中的元素必须是 QuestionAnswerEpisode。")
    if not all(isinstance(concept, SemanticConcept) for concept in selected_concepts):
        raise TypeError("recent_concepts 中的元素必须是 SemanticConcept。")

    report_path = Path(output_path)
    # 确保父目录存在,不存在则创建
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "report_version": 2,
        "generated_at": report_time.astimezone(timezone.utc).isoformat(),
        "progress": {
            "document_count": progress.document_count,
            "question_count": progress.question_count,
            "note_count": progress.note_count,
            "concept_count": progress.concept_count,
        },
        "suggestions": [
            {
                "title": suggestion.title,
                "reason": suggestion.reason,
                "next_action": suggestion.next_action,
            }
            for suggestion in build_learning_suggestions(progress)
        ],
        "recent_records": {
            "notes": [
                {
                    "content": note.content,
                    "document_id": note.document_id,
                    "created_at": note.created_at.astimezone(timezone.utc).isoformat(),
                }
                for note in selected_notes
            ],
            "episodes": [
                {
                    "question": episode.question,
                    "answer": episode.answer,
                    "citations": [
                        {
                            "source_file": citation.source_file,
                            "section_path": citation.section_path,
                            "chunk_index": citation.chunk_index,
                        }
                        for citation in episode.citations
                    ],
                    "created_at": episode.created_at.astimezone(timezone.utc).isoformat(),
                }
                for episode in selected_episodes
            ],
            "concepts": [
                {
                    "name": concept.name,
                    "summary": concept.summary,
                    "user_understanding": concept.user_understanding,
                    "created_at": concept.created_at.astimezone(timezone.utc).isoformat(),
                }
                for concept in selected_concepts
            ],
        },
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_path
