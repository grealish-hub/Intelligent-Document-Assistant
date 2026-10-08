"""Gradio 最小问答界面的会话管理与展示适配。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Callable

import gradio as gr

from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    QuestionAnswerAppConfig,
    create_document_indexing_service,
    create_learning_consolidation_service,
    create_learning_service,
    create_question_answer_service,
    list_document_collection_names,
)
from app.documents import (
    DocumentIndexingResult,
    DocumentIndexingService,
    DocumentProcessor,
    MarkdownStructureAnalysis,
)
from app.learning import ConceptReviewItem, LearningService, MemoryConsolidationDraft
from app.memory import (
    DocumentPerception,
    EpisodeArchiveRecord,
    MemoryMaintenanceRecord,
    SavedMemoryConsolidation,
)
from app.retrieval.retrievers import IndexedDocument
from app.qa.service import QuestionAnswerResult, QuestionAnswerService

RETRIEVER_MODE_CHOICES = (
    ("向量检索", "vector"),
    ("BM25 词法检索", "bm25"),
    ("向量 + BM25 融合（RRF）", "hybrid"),
)
MARKDOWN_SPLIT_MODE_CHOICES = (
    ("按 Markdown 标题切分", "markdown_headings"),
    ("按纯文本切分", "plain_text"),
)


@dataclass(slots=True)
class _SessionService:
    """某个浏览器会话当前使用的服务及其创建配置。"""

    config: QuestionAnswerAppConfig
    service: QuestionAnswerService

# 会话管理适配器
class SessionQuestionAnswerServices:
    """以浏览器会话 ID 隔离不可序列化的问答服务实例。"""

    def __init__(
        self,
        service_factory: Callable[[QuestionAnswerAppConfig], QuestionAnswerService],
    ) -> None:
        """保存创建真实问答服务的工厂函数。"""
        self._service_factory = service_factory # 问答服务工厂函数
        self._services: dict[str, _SessionService] = {} # 会话缓存字典
        self._lock = RLock()

    def get_or_create(
        self,
        session_hash: str,
        config: QuestionAnswerAppConfig,
    ) -> QuestionAnswerService:
        """取得当前会话服务；配置变更时创建新的独立会话服务。"""
        if not isinstance(session_hash, str) or not session_hash.strip():
            raise ValueError("浏览器会话 ID 不能为空。")

        # 加锁
        with self._lock:
            current = self._services.get(session_hash)
            if current is not None and current.config == config:
                return current.service # 如果会话已存在且配置没有变化,直接返回已有服务

            # 如果会话不存在或配置有变化,则创建新服务
            service = self._service_factory(config)
            self._services[session_hash] = _SessionService(
                config=config,
                service=service,
            ) #这里使用字典赋值,而不用update或setdefault
            # 意味着旧的 _SessionService 对象失去引用，自动进入 Python GC 回收流程。
            # 旧服务中持有的模型连接、内存中的工作记忆等资源也随之释放。
            return service

    # 清除 working Memory, 不处理Episode Memory
    def clear(self, session_hash: str) -> None:
        """清空当前会话的工作记忆，保留其服务配置和 SQLite 历史。"""
        with self._lock:
            current = self._services.get(session_hash)
            # 如果会话不存在,则直接返回
            if current is not None:
                current.service.clear_session() # 委托调用

    def discard(self, session_hash: str) -> None:
        """在浏览器会话结束时移除服务引用，允许其被 Python 回收。"""
        with self._lock:
            self._services.pop(session_hash, None) # 移除字典条目

# 配置适配器
def build_web_config(
    collection_name: str,
    retriever_mode: str = "vector",
    use_semantic_memory: bool = False,
    use_consolidated_memory: bool = False,
) -> QuestionAnswerAppConfig:
    """把界面中的集合名、检索模式和两类长期记忆开关转换为问答配置。"""
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Chroma 集合名不能为空。")
    if retriever_mode not in ("vector", "bm25", "hybrid"):
        raise ValueError("检索模式必须是 vector、bm25 或 hybrid。")
    if type(use_semantic_memory) is not bool:
        raise TypeError("语义记忆开关必须是布尔值。")
    if type(use_consolidated_memory) is not bool:
        raise TypeError("整合记忆开关必须是布尔值。")

    return QuestionAnswerAppConfig(
        collection_name=collection_name.strip(),
        retriever_mode=retriever_mode,
        use_semantic_memory=use_semantic_memory,
        use_consolidated_memory=use_consolidated_memory,
    )


# 展示适配器
def format_citations(result: QuestionAnswerResult) -> str:
    """将结构化引用转换为适合 Markdown 展示的文本。"""
    if not result.citations:
        return "暂无可展示的引用。"

    lines = ["### 引用资料"]
    for index, citation in enumerate(result.citations, start=1):
        lines.append(
            f"{index}. `{citation.source_file}` · "
            f"{citation.section_path} · 块 {citation.chunk_index}"
        )
    return "\n".join(lines)

# 展示适配器,整个文件的入口函数
def ask_in_session(
    question: str,
    collection_name: str,
    retriever_mode: str,
    use_semantic_memory: bool,
    session_hash: str,
    services: SessionQuestionAnswerServices,
    *,
    use_consolidated_memory: bool = False,
) -> tuple[str, str, str]:
    """执行一次界面问答，并返回答案、引用和状态展示文本。"""
    config = build_web_config(
        collection_name,
        retriever_mode,
        use_semantic_memory,
        use_consolidated_memory,
    )
    result = services.get_or_create(session_hash, config).ask(question)
    if result.episode_id is None:
        status = "本轮未启用情景记忆保存。"
    else:
        status = f"本轮问答已保存为情景记忆，ID={result.episode_id}。"
    if use_semantic_memory:
        status += " 已启用概念记忆辅助。"
    if use_consolidated_memory:
        status += " 已启用整合记忆辅助（仅使用已确认保存的摘要）。"
    return result.answer, format_citations(result), status


def format_indexing_result(result: DocumentIndexingResult) -> str:
    """将索引服务结果转换为页面中的 Markdown 状态说明。"""
    lines = [
        "### 索引完成",
        f"- 文档：`{result.source_file}`",
        f"- 文档 ID：`{result.document_id}`",
        f"- 切分模式：`{result.structure_mode}`",
        f"- 文本块：{result.chunk_count}，写入：{result.indexed_count}",
    ]
    if result.memory_warning is not None:
        lines.append(f"- 警告：{result.memory_warning}")
    elif result.perception is not None and result.progress is not None:
        lines.append(
            "- 学习进度："
            f"文档={result.progress.document_count}，"
            f"问答={result.progress.question_count}，"
            f"笔记={result.progress.note_count}，"
            f"概念={result.progress.concept_count}"
        )
    return "\n".join(lines)


def format_document_perception(perception: DocumentPerception | None) -> str:
    """将已保存的文档感知转换为文档库中的客观信息与使用提示。"""
    if perception is None:
        return "### 文档感知\n尚未找到该文档的感知记录。"

    if perception.structure_mode == "markdown_headings":
        recommendation = (
            "当前索引使用可信的 Markdown 标题切分；章节路径可用于定位，"
            "但回答时仍应核对引用原文。"
        )
    elif perception.structure_mode == "plain_text":
        recommendation = (
            "当前索引未依赖标题切分，章节路径可能显示为“无标题正文”；"
            "提问时建议使用更具体的关键词，并核对引用原文。"
        )
    else:
        recommendation = "未识别该结构模式的推荐策略，请结合引用原文进行核对。"

    return "\n".join(
        [
            "### 文档感知",
            f"- 文档：`{perception.source_file}`",
            f"- 文档 ID：`{perception.document_id}`",
            f"- 格式与大小：`{perception.file_format}` · {perception.file_size_bytes} 字节",
            f"- 切分模式：`{perception.structure_mode}`",
            f"- Markdown 特征：表格 {perception.table_count} 个 · 图片 {perception.image_count} 个",
            f"- 使用提示：{recommendation}",
        ]
    )


def index_uploaded_markdown(
    uploaded_path: str | None,
    collection_name: str,
    indexing_service_factory: Callable[
        [DocumentIndexingAppConfig], DocumentIndexingService
    ],
    split_mode: str = "markdown_headings",
) -> tuple[str, str]:
    """把页面选择的切分模式传入文档索引服务。"""
    if uploaded_path is None:
        raise ValueError("请先上传一个 Markdown 文件。")
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Chroma 集合名不能为空。")
    if split_mode not in ("markdown_headings", "plain_text"):
        raise ValueError("切分模式必须是 markdown_headings 或 plain_text。")
    config = DocumentIndexingAppConfig(collection_name=collection_name.strip())
    result = indexing_service_factory(config).index_uploaded_markdown(
        uploaded_path,
        split_mode=split_mode,
    )
    return config.collection_name, format_indexing_result(result)


def format_markdown_structure_analysis(
    analysis: MarkdownStructureAnalysis,
) -> str:
    """把 Markdown 结构分析结果转换成页面可读的说明。"""
    if not isinstance(analysis, MarkdownStructureAnalysis):
        raise TypeError("analysis 必须是 MarkdownStructureAnalysis。")

    heading_levels = (
        "、".join(f"H{level}" for level in analysis.heading_levels)
        if analysis.heading_levels
        else "未检测到"
    )
    mode_labels = {
        mode: label for label, mode in MARKDOWN_SPLIT_MODE_CHOICES
    }
    return "\n".join(
        [
            "### Markdown 结构分析",
            f"- 有效标题：{analysis.heading_count} 个（{heading_levels}）",
            f"- 含正文的标题章节：{analysis.non_empty_section_count} 个",
            f"- 建议切分模式：**{mode_labels[analysis.recommended_mode]}**",
            f"- 建议理由：{analysis.recommendation_reason}",
        ]
    )


def analyze_uploaded_markdown(uploaded_path: str | None) -> tuple[str, str]:
    """读取界面上传的 Markdown，返回结构说明和建议的切分模式。"""
    if not isinstance(uploaded_path, str) or not uploaded_path.strip():
        raise ValueError("请先上传一个 Markdown 文件，再进行结构分析。")

    analysis = DocumentProcessor.analyze_markdown_file(uploaded_path)
    return format_markdown_structure_analysis(analysis), analysis.recommended_mode


def format_document_catalog(documents: list[IndexedDocument]) -> str:
    """把当前集合的文档摘要变成页面可读的目录。"""
    if not documents:
        return "当前集合尚未包含已索引文档。"
    lines = ["### 当前集合中的文档"]
    for document in documents:
        lines.append(
            f"- `{document.source_file}` · 文本块 {document.chunk_count} · "
            f"ID：`{document.document_id}`"
        )
    return "\n".join(lines)


def document_choices(documents: list[IndexedDocument]) -> list[tuple[str, str]]:
    """生成下拉框的显示标签与真实 document_id 值。"""
    return [
        (
            f"{document.source_file}（{document.chunk_count} 块，{document.document_id}）",
            document.document_id,
        )
        for document in documents
    ]


def get_collection_catalog(
    collection_name: str,
    indexing_service_factory: Callable[
        [DocumentIndexingAppConfig], DocumentIndexingService
    ],
) -> tuple[str, list[tuple[str, str]]]:
    """读取指定集合的文档目录，供刷新和删除后复用。"""
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Chroma 集合名不能为空。")
    service = indexing_service_factory(
        DocumentIndexingAppConfig(collection_name=collection_name.strip())
    )
    documents = service.list_indexed_documents()
    return format_document_catalog(documents), document_choices(documents)


def get_document_perception_display(
    document_id: str | None,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> str:
    """读取指定文档的感知记忆，并格式化为文档库展示内容。"""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("请先从目录中选择文档。")
    service = learning_service_factory(LearningAppConfig())
    return format_document_perception(service.get_document_perception(document_id))


def delete_indexed_document(
    collection_name: str,
    document_id: str | None,
    indexing_service_factory: Callable[
        [DocumentIndexingAppConfig], DocumentIndexingService
    ],
) -> tuple[str, str, list[tuple[str, str]]]:
    """删除用户明确选中的文档，并返回更新后的目录。"""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("请先从目录中选择需要删除的文档。")
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Chroma 集合名不能为空。")
    service = indexing_service_factory(
        DocumentIndexingAppConfig(collection_name=collection_name.strip())
    )
    deletion = service.delete_document(document_id)
    catalog, choices = get_collection_catalog(
        collection_name, indexing_service_factory
    )
    status = f"已从集合删除该文档的 {deletion.chunk_count} 个文本块。"
    if deletion.deleted_upload_paths:
        deleted_files = "、".join(f"`{path.name}`" for path in deletion.deleted_upload_paths)
        status += f"已同时清理上传副本：{deleted_files}。"
    if deletion.cleanup_warning is not None:
        status += f"上传副本清理警告：{deletion.cleanup_warning}"
    return status, catalog, choices


def get_collection_name_choices(
    collection_name_reader: Callable[[], list[str]],
) -> list[str]:
    """读取集合列表，并保持界面层不知道 Chroma 客户端细节。"""
    names = collection_name_reader()
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("集合列表包含无效名称。")
    return sorted(set(names))


def format_learning_center(service: LearningService) -> tuple[str, str, str]:
    """集中格式化学习进度、建议和最近沉淀，保持界面层不理解数据对象。"""
    progress = service.get_progress()
    overview = "\n".join(
        [
            "### 学习进度",
            f"- 已索引文档：{progress.document_count}",
            f"- 已保存问答：{progress.question_count}",
            f"- 学习笔记：{progress.note_count}",
            f"- 结构化概念：{progress.concept_count}",
        ]
    )
    suggestions = service.get_suggestions()
    suggestion_text = "\n".join(
        [
            "### 当前建议",
            *[
                f"{index}. **{suggestion.title}**  \\n"
                f"原因：{suggestion.reason}  \\n"
                f"下一步：{suggestion.next_action}"
                for index, suggestion in enumerate(suggestions, start=1)
            ],
        ]
    )
    notes = service.list_recent_notes(limit=10)
    concepts = service.list_recent_concepts(limit=10)
    episodes = service.list_recent_episodes(limit=10)

    # 格式化最近学习沉淀
    record_lines = ["### 最近学习沉淀", "#### 笔记"]
    record_lines.extend(
        f"- {note.content}"
        + (f"（关联文档：`{note.document_id}`）" if note.document_id else "")
        for note in notes
    )
    if not notes:
        record_lines.append("- 暂无笔记。")

    record_lines.append("#### 概念")
    record_lines.extend(
        f"- **{concept.name}**：{concept.summary}（我的理解：{concept.user_understanding}）"
        for concept in concepts
    )
    if not concepts:
        record_lines.append("- 暂无概念。")

    # 格式化近期问答历史
    record_lines.append("#### 近期问答历史")
    if not episodes:
        record_lines.append("- 暂无问答历史。")
    for index, episode in enumerate(episodes, start=1):
        created_at = episode.created_at.astimezone(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        record_lines.extend(
            [
                f"##### 问答 {index}（{created_at}）",
                f"**问题**：{episode.question}",
                f"**回答**：{episode.answer}",
            ]
        )
        if episode.citations:
            record_lines.append("**引用**：")
            record_lines.extend(
                f"- `{citation.source_file}` · {citation.section_path} · "
                f"块 {citation.chunk_index}"
                for citation in episode.citations
            )
        else:
            record_lines.append("**引用**：暂无引用。")
    return overview, suggestion_text, "\n".join(record_lines)


def format_concept_review_items(items: list[ConceptReviewItem]) -> str:
    """将概念复习清单转换为先自测、再对照的 Markdown 内容。"""
    if not items:
        return "### 概念复习清单\n暂无已保存的概念，请先沉淀一个概念。"

    lines = ["### 概念复习清单", "请先自行复述，再查看下方对照内容。"]
    for index, item in enumerate(items, start=1):
        lines.extend(
            [
                f"#### {index}. {item.name}",
                f"- 自测问题：{item.self_test_question}",
                f"- 客观总结：{item.summary}",
                f"- 我的理解：{item.user_understanding}",
            ]
        )
    return "\n".join(lines)


def get_concept_review(
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> str:
    """读取最近概念并生成固定规则的复习清单。"""
    return format_concept_review_items(
        learning_service_factory(LearningAppConfig()).get_concept_review_items()
    )


def get_learning_center(
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, str, str]:
    """创建学习服务并读取当前持久化学习状态。"""
    return format_learning_center(learning_service_factory(LearningAppConfig()))


def format_memory_maintenance_preview(
    records: list[MemoryMaintenanceRecord],
) -> str:
    """将只读候选记录格式化为可人工复查的 Markdown 清单。"""
    lines = [
        "### 记忆整理候选（只读预览）",
        "以下记录仅供复查；当前功能不会归档、删除或修改任何记录。",
    ]
    if not records:
        lines.append("没有找到早于截止时间的候选记录。")
        return "\n".join(lines)

    type_labels = {"episode": "问答", "concept": "概念", "note": "笔记"}
    for record in records:
        created_at = record.created_at.astimezone(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        lines.extend(
            [
                f"#### {type_labels[record.record_type]} #{record.record_id} · {created_at}",
                f"**{record.title}**",
                record.preview,
            ]
        )
    if len(records) == 100:
        lines.append("\n已达到单次预览上限 100 条；如需继续检查，请缩小日期范围或类型。")
    return "\n".join(lines)


def parse_memory_cutoff(cutoff_text: str) -> datetime:
    """解析 UTC 日期或带时区的 ISO 日期时间。"""
    if not isinstance(cutoff_text, str) or not cutoff_text.strip():
        raise ValueError("请填写截止日期，例如 2026-01-01。")
    normalized_cutoff = cutoff_text.strip()
    try:
        cutoff = datetime.fromisoformat(normalized_cutoff.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("日期格式无效，请使用 YYYY-MM-DD 或带时区的 ISO 日期时间。") from error
    if len(normalized_cutoff) == 10 and cutoff.tzinfo is None:
        return cutoff.replace(tzinfo=timezone.utc)
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("日期时间请包含时区，例如 2026-01-01T00:00:00+08:00。")
    return cutoff


def preview_learning_memory(
    cutoff_text: str,
    record_types: list[str] | None,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> str:
    """解析界面截止时间并请求学习服务返回只读候选记录。"""
    records = learning_service_factory(LearningAppConfig()).preview_older_memories(
        parse_memory_cutoff(cutoff_text),
        tuple(record_types or ()),
    )
    return format_memory_maintenance_preview(records)


def draft_episode_consolidation_preview(
    cutoff_text: str,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, str, list[int]]:
    """调用学习服务生成可编辑的临时摘要、来源展示文本和来源编号。"""
    draft: MemoryConsolidationDraft = learning_service_factory(
        LearningAppConfig()
    ).draft_episode_consolidation(parse_memory_cutoff(cutoff_text))
    if not draft.source_record_ids:
        return draft.summary, "没有关联来源问答。", []
    source_ids = "、".join(f"#{record_id}" for record_id in draft.source_record_ids)
    return (
        draft.summary,
        f"来源问答记录：{source_ids}。请核对摘要与原始记录；当前尚未保存。",
        list(draft.source_record_ids),
    )


def format_saved_memory_consolidations(
    records: list[SavedMemoryConsolidation],
) -> str:
    """格式化最近已确认保存的整合记忆及其来源。"""
    if not records:
        return "### 已保存的整合记忆\n暂无已保存的整合记忆。"
    lines = ["### 已保存的整合记忆"]
    for record in records:
        created_at = record.created_at.astimezone(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        source_ids = "、".join(f"#{episode_id}" for episode_id in record.source_episode_ids)
        lines.extend(
            [
                f"#### 整合记忆 #{record.consolidation_id} · {created_at}",
                f"来源问答：{source_ids}",
                record.summary,
            ]
        )
    return "\n".join(lines)


def save_learning_consolidation(
    summary: str,
    source_episode_ids: list[int] | None,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, str]:
    """显式保存用户编辑后的摘要，并刷新最近的整合记忆列表。"""
    service = learning_service_factory(LearningAppConfig())
    consolidation_id = service.save_memory_consolidation(
        summary,
        tuple(source_episode_ids or ()),
    )
    records = service.list_recent_memory_consolidations(limit=10)
    formatted = format_saved_memory_consolidations(records)
    return formatted, f"整合记忆已保存，ID={consolidation_id}；原问答仍保留。"


def get_saved_memory_consolidations(
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> str:
    """读取已保存的整合记忆。"""
    return format_saved_memory_consolidations(
        learning_service_factory(LearningAppConfig()).list_recent_memory_consolidations(
            limit=10
        )
    )


def format_archive_episode_choices(
    records: list[EpisodeArchiveRecord],
) -> list[tuple[str, int]]:
    """以明确的数据库 ID 标记可选问答，避免只凭相似标题操作。"""
    return [
        (
            f"#{record.episode_id} · "
            f"{record.episode.created_at.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
            f"{' '.join(record.episode.question.split())[:70]}",
            record.episode_id,
        )
        for record in records
    ]


def format_archive_source_preview(records: list[EpisodeArchiveRecord]) -> str:
    """展示摘要来源问答的原始问题、回答片段及当前归档状态。"""
    if not records:
        return "该整合记忆没有可展示的来源问答。"
    lines = ["### 所选整合记忆的来源问答", "请逐条核对后再勾选；只会归档你勾选的记录。"]
    for record in records:
        state = "已归档" if record.archived_at is not None else "未归档"
        created_at = record.episode.created_at.astimezone(timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        answer = record.episode.answer[:300]
        if len(record.episode.answer) > 300:
            answer += "…（展示已截断，原文仍保留）"
        lines.extend(
            [
                f"#### 问答 #{record.episode_id} · {created_at} · {state}",
                f"问题：{record.episode.question}\n",
                f"回答预览：{answer}",
            ]
        )
    return "\n".join(lines)


def format_archived_episode_preview(records: list[EpisodeArchiveRecord]) -> str:
    """展示归档区，恢复时仍以原问答 ID 为准。"""
    if not records:
        return "### 已归档问答\n暂无已归档问答。"
    lines = ["### 已归档问答（最近 100 条）"]
    for record in records:
        archived_at = (
            record.archived_at.astimezone(timezone.utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
            if record.archived_at is not None
            else "未知时间"
        )
        lines.append(
            f"- #{record.episode_id} · 归档于 {archived_at} · "
            f"{record.episode.question[:100]}"
        )
    return "\n".join(lines)


def get_episode_archive_overview(
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[list[tuple[str, int]], str, list[tuple[str, int]]]:
    """刷新摘要选择项和可恢复的已归档问答。"""
    service = learning_service_factory(LearningAppConfig())
    consolidations = service.list_recent_memory_consolidations(limit=100)
    consolidation_choices = [
        (
            f"整合记忆 #{item.consolidation_id} · "
            f"{item.created_at.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
            f"{' '.join(item.summary.split())[:60]}",
            item.consolidation_id,
        )
        for item in consolidations
    ]
    archived = service.list_archived_episodes(limit=100)
    return (
        consolidation_choices,
        format_archived_episode_preview(archived),
        format_archive_episode_choices(archived),
    )


def get_episode_archive_sources(
    consolidation_id: int,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, list[tuple[str, int]]]:
    """读取一条摘要的来源记录；已归档记录展示但不再可勾选。"""
    records = learning_service_factory(
        LearningAppConfig()
    ).list_consolidation_source_episodes(consolidation_id)
    return (
        format_archive_source_preview(records),
        format_archive_episode_choices(
            [record for record in records if record.archived_at is None]
        ),
    )


def archive_learning_episodes(
    consolidation_id: int,
    episode_ids: list[int] | None,
    confirmed: bool,
    session_hash: str,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
    services: SessionQuestionAnswerServices,
) -> str:
    """执行显式归档，并清空当前浏览器会话的工作记忆。"""
    if confirmed is not True:
        raise ValueError("请先勾选确认归档。")
    if not episode_ids:
        raise ValueError("请至少选择一条来源问答。")
    if not isinstance(session_hash, str) or not session_hash.strip():
        raise ValueError("浏览器会话 ID 不能为空。")
    service = learning_service_factory(LearningAppConfig())
    service.archive_episodes(consolidation_id, tuple(episode_ids))
    try:
        services.clear(session_hash)
    except Exception as error:
        return (
            f"已归档 {len(episode_ids)} 条问答；但清空当前会话工作记忆失败：{error}。"
            "请点击问答页的“新对话”后再提问。"
        )
    return (
        f"已归档 {len(episode_ids)} 条问答，原文和引用仍可恢复；"
        "当前浏览器会话的工作记忆已清空。其他已打开的会话请各自开启新对话。"
    )


def save_learning_note(
    content: str,
    document_id: str | None,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, str, str, str]:
    """保存笔记并返回完整刷新后的学习中心。"""
    service = learning_service_factory(LearningAppConfig())
    note_id = service.record_note(content, document_id=document_id or None)
    overview, suggestions, records = format_learning_center(service)
    return "", overview, suggestions, records + f"\n\n已保存笔记，ID={note_id}。"


def save_learning_concept(
    name: str,
    summary: str,
    user_understanding: str,
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, str, str, str, str, str]:
    """保存概念并返回完整刷新后的学习中心。"""
    service = learning_service_factory(LearningAppConfig())
    concept_id = service.record_concept(name, summary, user_understanding)
    overview, suggestions, records = format_learning_center(service)
    return "", "", "", overview, suggestions, records + f"\n\n已保存概念，ID={concept_id}。"


def export_learning_report(
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
    *,
    report_directory: str | Path = "data/reports",
) -> Path:
    """生成带 UTC 时间戳的报告，避免每次导出覆盖旧报告。"""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = Path(report_directory) / f"learning_report_{timestamp}.json"
    return learning_service_factory(LearningAppConfig()).export_report(output_path)


DEFAULT_COLLECTION_NAME = "ali_interview_markdown"
# 注册表本身是进程级的；其中的问答服务仍按浏览器会话隔离。
_services = SessionQuestionAnswerServices(create_question_answer_service)


def _session_hash(request: gr.Request) -> str:
    """读取 Gradio 为当前页面生成的唯一会话标识。"""
    if request.session_hash is None:
        raise RuntimeError("Gradio 没有提供当前浏览器会话 ID。")
    return request.session_hash


def handle_ask(
    question: str,
    collection_name: str,
    retriever_mode: str,
    use_semantic_memory: bool,
    use_consolidated_memory: bool,
    request: gr.Request,
) -> tuple[str, str, str]:
    """把 Gradio 事件转换为带检索模式的服务层问答调用。"""
    try:
        return ask_in_session(
            question,
            collection_name,
            retriever_mode,
            use_semantic_memory,
            _session_hash(request),
            _services,
            use_consolidated_memory=use_consolidated_memory,
        )
    except Exception as error:
        return "", "", f"问答失败：{error}"


def handle_new_conversation(request: gr.Request) -> tuple[str, str, str, str]:
    """清空当前会话的工作记忆与页面展示，不删除 SQLite 历史。"""
    try:
        _services.clear(_session_hash(request))
    except Exception as error:
        return "", "", "", f"清空会话失败：{error}"
    return "", "", "", "已开始新的对话；历史情景记忆仍保留在 SQLite 中。"


def handle_index(
    uploaded_path: str | None,
    collection_name: str,
    split_mode: str,
    progress: gr.Progress = gr.Progress(),
) -> tuple[gr.Dropdown, str, str, gr.Dropdown, str]:
    """建立上传 Markdown 的索引，并把目标集合名同步回问答区。"""
    try:
        progress(0, desc="正在准备 Markdown 文档……")
        updated_collection_name, index_status = index_uploaded_markdown(
            uploaded_path,
            collection_name,
            create_document_indexing_service,
            split_mode,
        )
        progress(1, desc="索引完成。")
        catalog, choices = get_collection_catalog(
            updated_collection_name,
            create_document_indexing_service,
        )
        collection_choices = get_collection_name_choices(list_document_collection_names)
        return (
            gr.Dropdown(
                choices=collection_choices,
                value=updated_collection_name,
                allow_custom_value=True,
            ),
            index_status,
            catalog,
            gr.Dropdown(choices=choices, value=None),
            "",
        )
    except Exception as error:
        return (
            gr.Dropdown(value=collection_name, allow_custom_value=True),
            f"建立索引失败：{error}",
            "",
            gr.Dropdown(),
            "",
        )


def handle_analyze_markdown(uploaded_path: str | None) -> tuple[str, gr.Radio]:
    """响应 Markdown 上传事件并更新结构说明与建议模式选择。"""
    if uploaded_path is None:
        return "上传 Markdown 文件后，这里会显示结构分析和切分建议。", gr.Radio(
            choices=MARKDOWN_SPLIT_MODE_CHOICES,
            value="plain_text",
        )

    try:
        analysis_text, recommended_mode = analyze_uploaded_markdown(uploaded_path)
    except Exception as error:
        return (
            f"### Markdown 结构分析\n分析失败：{error}",
            gr.Radio(
                choices=MARKDOWN_SPLIT_MODE_CHOICES,
                value="plain_text",
            ),
        )

    return (
        analysis_text,
        gr.Radio(
            choices=MARKDOWN_SPLIT_MODE_CHOICES,
            value=recommended_mode,
        ),
    )


def handle_refresh_collections(collection_name: str) -> tuple[gr.Dropdown, str]:
    """读取本地 Chroma 的已有集合，并保留用户正在输入的新名称。"""
    try:
        choices = get_collection_name_choices(list_document_collection_names)
        normalized_name = collection_name.strip() if isinstance(collection_name, str) else ""
        return (
            gr.Dropdown(
                choices=choices,
                value=normalized_name or None,
                allow_custom_value=True,
            ),
            f"已读取 {len(choices)} 个 Chroma 集合。",
        )
    except Exception as error:
        return (
            gr.Dropdown(value=collection_name, allow_custom_value=True),
            f"读取集合列表失败：{error}",
        )


def handle_refresh_catalog(collection_name: str) -> tuple[str, gr.Dropdown, str, str]:
    """刷新当前集合的文档目录。"""
    try:
        catalog, choices = get_collection_catalog(
            collection_name,
            create_document_indexing_service,
        )
        return catalog, gr.Dropdown(choices=choices, value=None), "目录已刷新。", ""
    except Exception as error:
        return "", gr.Dropdown(choices=[], value=None), f"读取目录失败：{error}", ""


def handle_show_document_perception(document_id: str | None) -> str:
    """读取选中文档的感知记忆，并转换为页面可展示的状态。"""
    try:
        return get_document_perception_display(document_id, create_learning_service)
    except Exception as error:
        return f"读取文档感知失败：{error}"


def handle_delete_document(
    collection_name: str,
    document_id: str | None,
) -> tuple[str, gr.Dropdown, str, str]:
    """删除已明确选择的一份文档，避免按文件名误删。"""
    try:
        status, catalog, choices = delete_indexed_document(
            collection_name,
            document_id,
            create_document_indexing_service,
        )
        return catalog, gr.Dropdown(choices=choices, value=None), status, ""
    except Exception as error:
        return "", gr.Dropdown(), f"删除失败：{error}", ""


def handle_refresh_learning() -> tuple[str, str, str, str]:
    """刷新学习中心；最后一个返回值是状态提示。"""
    try:
        overview, suggestions, records = get_learning_center(create_learning_service)
        return overview, suggestions, records, "学习中心已刷新。"
    except Exception as error:
        return "", "", "", f"读取学习记录失败：{error}"


def handle_preview_learning_memory(
    cutoff_text: str,
    record_types: list[str] | None,
) -> tuple[str, str]:
    """处理记忆整理预览请求；异常只反馈给页面，不触碰持久化数据。"""
    try:
        preview = preview_learning_memory(
            cutoff_text,
            record_types,
            create_learning_service,
        )
        return preview, "候选清单已生成；本次操作为只读预览。"
    except Exception as error:
        return "", f"生成记忆整理预览失败：{error}"


def handle_draft_episode_consolidation(
    cutoff_text: str,
) -> tuple[str, str, list[int], str]:
    """仅在用户点击整合按钮时调用聊天模型生成临时草稿。"""
    try:
        summary, sources, source_ids = draft_episode_consolidation_preview(
            cutoff_text,
            create_learning_consolidation_service,
        )
        return summary, sources, source_ids, "草稿已生成；修改并确认后才会保存。"
    except Exception as error:
        return "", "", [], f"生成问答整合草稿失败：{error}"


def handle_save_memory_consolidation(
    summary: str,
    source_episode_ids: list[int] | None,
) -> tuple[str, str]:
    """处理用户明确确认的摘要保存请求。"""
    try:
        return save_learning_consolidation(
            summary,
            source_episode_ids,
            create_learning_service,
        )
    except Exception as error:
        return "", f"保存整合记忆失败：{error}"


def handle_refresh_memory_consolidations() -> str:
    """刷新已保存整合记忆的只读展示。"""
    try:
        return get_saved_memory_consolidations(create_learning_service)
    except Exception as error:
        return f"读取已保存整合记忆失败：{error}"


def handle_refresh_episode_archive() -> tuple[
    gr.Dropdown, str, gr.CheckboxGroup, str, gr.Dropdown, gr.Checkbox, str
]:
    """刷新归档控制区，同时撤销此前的勾选和确认。"""
    try:
        consolidation_choices, archived_text, restore_choices = (
            get_episode_archive_overview(create_learning_service)
        )
        return (
            gr.Dropdown(choices=consolidation_choices, value=None),
            "先选择一条已保存的整合记忆。",
            gr.CheckboxGroup(choices=[], value=[]),
            archived_text,
            gr.Dropdown(choices=restore_choices, value=None),
            gr.Checkbox(value=False),
            "归档与恢复清单已刷新。",
        )
    except Exception as error:
        return (
            gr.Dropdown(choices=[], value=None),
            "",
            gr.CheckboxGroup(choices=[], value=[]),
            "",
            gr.Dropdown(choices=[], value=None),
            gr.Checkbox(value=False),
            f"刷新归档清单失败：{error}",
        )


def handle_select_archive_consolidation(
    consolidation_id: int | None,
) -> tuple[str, gr.CheckboxGroup, gr.Checkbox, str]:
    """切换摘要时重新读取来源，清除旧摘要的选择和确认。"""
    if consolidation_id is None:
        return (
            "先选择一条已保存的整合记忆。",
            gr.CheckboxGroup(choices=[], value=[]),
            gr.Checkbox(value=False),
            "",
        )
    try:
        preview, choices = get_episode_archive_sources(
            consolidation_id, create_learning_service
        )
        return (
            preview,
            gr.CheckboxGroup(choices=choices, value=[]),
            gr.Checkbox(value=False),
            "来源问答已加载；已归档记录不可再次勾选。",
        )
    except Exception as error:
        return (
            "",
            gr.CheckboxGroup(choices=[], value=[]),
            gr.Checkbox(value=False),
            f"读取摘要来源失败：{error}",
        )


def handle_archive_selection_change() -> gr.Checkbox:
    """选择的问答发生变化时，要求重新确认当前这一组编号。"""
    return gr.Checkbox(value=False)


def handle_archive_selected_episodes(
    consolidation_id: int | None,
    episode_ids: list[int] | None,
    confirmed: bool,
    request: gr.Request,
) -> tuple:
    """确认归档后刷新两侧清单和学习记录，并清空当前问答展示。"""
    if consolidation_id is None:
        return (
            *([gr.update()] * 4), gr.Checkbox(value=False), gr.update(),
            "请先选择一条已保存的整合记忆。", *([gr.update()] * 4),
        )
    try:
        session_hash = _session_hash(request)
        status = archive_learning_episodes(
            consolidation_id,
            episode_ids,
            confirmed,
            session_hash,
            create_learning_service,
            _services,
        )
    except Exception as error:
        return (
            *([gr.update()] * 4), gr.Checkbox(value=False), gr.update(),
            f"归档未执行：{error}", *([gr.update()] * 4),
        )

    try:
        preview, choices = get_episode_archive_sources(
            consolidation_id, create_learning_service
        )
        _, archived_text, restore_choices = get_episode_archive_overview(
            create_learning_service
        )
        records = format_learning_center(
            create_learning_service(LearningAppConfig())
        )[2]
    except Exception as error:
        return (
            *([gr.update()] * 4), gr.Checkbox(value=False), gr.update(),
            f"{status} 但刷新页面清单失败：{error}", "", "", "",
            "归档已完成；当前问答展示已清空。",
        )
    return (
        preview,
        gr.CheckboxGroup(choices=choices, value=[]),
        archived_text,
        gr.Dropdown(choices=restore_choices, value=None),
        gr.Checkbox(value=False),
        records,
        status,
        "",
        "",
        "",
        "归档后已清空当前问答展示；下一轮从新的会话工作记忆开始。",
    )


def handle_restore_archived_episode(
    episode_id: int | None,
    consolidation_id: int | None,
) -> tuple:
    """按原 ID 恢复问答，更新归档区和当前选中摘要的来源。"""
    if episode_id is None:
        return (
            *([gr.update()] * 4), gr.Checkbox(value=False), gr.update(),
            "请先选择一条已归档问答。",
        )
    try:
        service = create_learning_service(LearningAppConfig())
        service.restore_episode(episode_id)
    except Exception as error:
        return (
            *([gr.update()] * 4), gr.Checkbox(value=False), gr.update(),
            f"恢复未执行：{error}",
        )

    try:
        _, archived_text, restore_choices = get_episode_archive_overview(
            create_learning_service
        )
        if consolidation_id is None:
            preview, choices = "先选择一条已保存的整合记忆。", []
        else:
            preview, choices = get_episode_archive_sources(
                consolidation_id, create_learning_service
            )
        records = format_learning_center(service)[2]
    except Exception as error:
        return (
            *([gr.update()] * 4), gr.Checkbox(value=False), gr.update(),
            f"问答 #{episode_id} 已恢复，但刷新页面清单失败：{error}",
        )
    return (
        preview,
        gr.CheckboxGroup(choices=choices, value=[]),
        archived_text,
        gr.Dropdown(choices=restore_choices, value=None),
        gr.Checkbox(value=False),
        records,
        f"问答 #{episode_id} 已按原编号恢复；原文和引用未改变。",
    )


def handle_save_note(
    content: str,
    document_id: str | None,
) -> tuple[str, str, str, str, str]:
    """保存笔记后清空输入并刷新学习展示。"""
    try:
        empty, overview, suggestions, records = save_learning_note(
            content,
            document_id,
            create_learning_service,
        )
        return empty, overview, suggestions, records, "笔记已保存。"
    except Exception as error:
        return content, "", "", "", f"保存笔记失败：{error}"


def handle_save_concept(
    name: str,
    summary: str,
    user_understanding: str,
) -> tuple[str, str, str, str, str, str, str, str]:
    """保存概念后清空三项输入并刷新学习展示。"""
    try:
        empty_name, empty_summary, empty_understanding, overview, suggestions, records = (
            save_learning_concept(
                name,
                summary,
                user_understanding,
                create_learning_service,
            )
        )
        return (
            empty_name,
            empty_summary,
            empty_understanding,
            overview,
            suggestions,
            records,
            "概念已保存。",
            "",
        )
    except Exception as error:
        return (
            name,
            summary,
            user_understanding,
            "",
            "",
            "",
            f"保存概念失败：{error}",
            "",
        )


def handle_show_concept_review() -> str:
    """读取语义记忆，并生成页面中的概念复习清单。"""
    try:
        return get_concept_review(create_learning_service)
    except Exception as error:
        return f"生成概念复习清单失败：{error}"


def handle_export_report() -> tuple[str, str]:
    """导出学习报告，并把文件路径交给 Gradio 下载组件。"""
    try:
        path = export_learning_report(create_learning_service)
        return str(path), f"学习报告已生成：`{path}`"
    except Exception as error:
        return "", f"导出报告失败：{error}"


def handle_unload(request: gr.Request) -> None:
    """在页面关闭或刷新时移除当前会话的服务实例。"""
    if request.session_hash is not None:
        _services.discard(request.session_hash)


def create_demo() -> gr.Blocks:
    """创建完整页面；模型、Chroma 与 SQLite 均在事件触发时才初始化。"""
    with gr.Blocks(title="智能文档问答助手") as demo:
        gr.Markdown("# 智能文档问答助手")
        gr.Markdown("文档、问答与学习记录均持久化在本地；连续提问会复用当前页面的工作记忆。")
        with gr.Row():
            collection_name = gr.Dropdown(
                label="当前 Chroma 集合名",
                choices=[DEFAULT_COLLECTION_NAME],
                value=DEFAULT_COLLECTION_NAME,
                allow_custom_value=True,
                info="同一集合内的文档会一起参与检索；不同主题建议使用不同集合。",
            )
            retriever_mode = gr.Dropdown(
                label="检索模式",
                choices=RETRIEVER_MODE_CHOICES,
                value="vector",
                info="不同文档适合的检索方式可能不同；切换模式会开始新的会话工作记忆。",
            )
            refresh_collections = gr.Button("刷新集合列表")
        collection_status = gr.Markdown("")

        with gr.Tabs():
            with gr.Tab("文档库"):
                gr.Markdown("上传文件时会写入上方集合。可在下方按文档精确删除误放内容。")
                with gr.Accordion("上传并建立 Markdown 索引", open=True):
                    uploaded_file = gr.File(
                        label="Markdown 文件",
                        file_types=[".md"],
                        type="filepath",
                    )
                    structure_analysis = gr.Markdown(
                        "上传 Markdown 文件后，这里会显示结构分析和切分建议。"
                    )
                    split_mode = gr.Radio(
                        label="切分模式选择",
                        choices=MARKDOWN_SPLIT_MODE_CHOICES,
                        value="plain_text",
                        info="本阶段先完成分析和选择展示；索引按选择切分将在下一阶段接入。",
                    )
                    index_button = gr.Button("建立索引", variant="primary")
                    index_status = gr.Markdown("")
                with gr.Accordion("其他格式转 Markdown（预留）", open=False):
                    gr.Markdown(
                        "当前仅支持直接上传 Markdown 文件。PDF、Word 等格式的转换入口暂未启用；"
                        "未来转换结果会进入上方相同的 Markdown 结构分析与索引流程。"
                    )
                with gr.Row():
                    refresh_catalog = gr.Button("刷新文档目录")
                    show_document_perception = gr.Button("查看文档感知")
                    delete_document = gr.Button("删除所选文档", variant="stop")
                document_catalog = gr.Markdown("点击“刷新文档目录”查看当前集合内容。")
                document_selector = gr.Dropdown(
                    label="选择文档（用于查看感知或删除）",
                    choices=[],
                    value=None,
                )
                document_perception = gr.Markdown("")
                catalog_status = gr.Markdown("")

            with gr.Tab("问答"):
                use_semantic_memory = gr.Checkbox(
                    label="使用已保存概念辅助理解问题",
                    value=False,
                    info=(
                        "仅帮助模型理解你的学习背景，不能作为事实或引用依据；"
                        "切换后会开始新的会话工作记忆。"
                    ),
                )
                use_consolidated_memory = gr.Checkbox(
                    label="使用已确认保存的整合记忆辅助理解问题",
                    value=False,
                    info=(
                        "使用学习中心保存的摘要帮助理解学习背景；"
                        "切换后再次提问会开始新的会话工作记忆。"
                    ),
                )
                question = gr.Textbox(
                    label="问题",
                    placeholder="例如：HashMap 链表达到什么条件会树化？",
                    lines=3,
                )
                with gr.Row():
                    submit = gr.Button("提交问题", variant="primary")
                    new_conversation = gr.Button("新对话")
                answer = gr.Markdown("等待提问。", label="回答")
                citations = gr.Markdown("", label="引用")
                question_status = gr.Markdown("", label="状态")

            with gr.Tab("学习中心"):
                refresh_learning = gr.Button("刷新学习进度")
                learning_overview = gr.Markdown("点击“刷新学习进度”读取记录。")
                learning_suggestions = gr.Markdown("")
                learning_records = gr.Markdown("")
                with gr.Accordion("记录学习笔记", open=False):
                    note_content = gr.Textbox(label="笔记内容", lines=4)
                    note_document_id = gr.Textbox(
                        label="关联文档 ID（可选）",
                        placeholder="可从“文档库”目录复制 document_id",
                    )
                    save_note = gr.Button("保存笔记")
                with gr.Accordion("沉淀结构化概念", open=False):
                    concept_name = gr.Textbox(label="概念名称")
                    concept_summary = gr.Textbox(label="客观总结", lines=3)
                    concept_understanding = gr.Textbox(label="我的理解", lines=3)
                    save_concept = gr.Button("保存概念")
                show_concept_review = gr.Button("生成概念复习清单")
                concept_review = gr.Markdown("")
                with gr.Accordion("记忆整理与选择性遗忘", open=False):
                    gr.Markdown(
                        "先按时间复查问答并保存经你确认的整合摘要；随后才可逐条选择"
                        "该摘要覆盖的原问答进行可恢复归档。概念和笔记仍只支持预览。"
                    )
                    memory_cutoff = gr.Textbox(
                        label="筛选早于此时间的记录（UTC 日期或带时区时间）",
                        placeholder="例如：2026-01-01",
                    )
                    memory_record_types = gr.CheckboxGroup(
                        choices=[
                            ("问答历史", "episode"),
                            ("结构化概念", "concept"),
                            ("学习笔记", "note"),
                        ],
                        value=["episode", "concept", "note"],
                        label="复查哪些记录",
                    )
                    preview_memory = gr.Button("预览候选记录")
                    memory_preview = gr.Markdown("")
                    memory_maintenance_status = gr.Markdown("")
                    gr.Markdown(
                        "可额外将截止时间之前最多 20 条问答内容发送给项目配置的聊天模型，"
                        "生成未保存的整合草稿；原问答不会被改动。"
                    )
                    draft_consolidation = gr.Button("生成问答整合草稿")
                    consolidation_draft = gr.Textbox(
                        label="整合草稿（可编辑；保存前请检查）",
                        lines=8,
                    )
                    consolidation_sources = gr.Markdown("")
                    consolidation_source_ids = gr.State([])
                    consolidation_status = gr.Markdown("")
                    save_consolidation = gr.Button("确认保存整合记忆")
                    refresh_consolidations = gr.Button("刷新已保存整合记忆")
                    saved_consolidations = gr.Markdown(
                        "点击“刷新已保存整合记忆”查看已保存内容。"
                    )
                    gr.Markdown(
                        "### 归档与恢复\n归档不会删除原问答、引用或整合摘要；"
                        "只有已保存摘要的来源问答可被归档。"
                    )
                    refresh_archive = gr.Button("刷新可归档摘要与归档区")
                    archive_consolidation = gr.Dropdown(
                        label="选择已保存的整合记忆",
                        choices=[],
                        value=None,
                    )
                    archive_sources = gr.Markdown("先刷新并选择一条已保存的整合记忆。")
                    archive_episode_ids = gr.CheckboxGroup(
                        label="逐条勾选要归档的来源问答",
                        choices=[],
                        value=[],
                    )
                    archive_confirmation = gr.Checkbox(
                        label="我已核对问答编号，确认归档所选记录（可恢复）",
                        value=False,
                    )
                    archive_selected = gr.Button("归档选中问答", variant="stop")
                    archived_episodes = gr.Markdown("点击上方刷新按钮查看归档区。")
                    restore_episode_id = gr.Dropdown(
                        label="选择要恢复的已归档问答 ID",
                        choices=[],
                        value=None,
                    )
                    restore_episode = gr.Button("恢复所选问答")
                    archive_status = gr.Markdown("")
                export_report = gr.Button("导出学习报告")
                report_file = gr.File(label="学习报告下载", interactive=False)
                learning_status = gr.Markdown("")

        event_inputs = [
            question,
            collection_name,
            retriever_mode,
            use_semantic_memory,
            use_consolidated_memory,
        ]
        event_outputs = [answer, citations, question_status]
        index_button.click(
            handle_index,
            inputs=[uploaded_file, collection_name, split_mode],
            outputs=[
                collection_name,
                index_status,
                document_catalog,
                document_selector,
                document_perception,
            ],
        )
        uploaded_file.change(
            handle_analyze_markdown,
            inputs=[uploaded_file],
            outputs=[structure_analysis, split_mode],
        )
        refresh_collections.click(
            handle_refresh_collections,
            inputs=[collection_name],
            outputs=[collection_name, collection_status],
        )
        refresh_catalog.click(
            handle_refresh_catalog,
            inputs=[collection_name],
            outputs=[
                document_catalog,
                document_selector,
                catalog_status,
                document_perception,
            ],
        )
        show_document_perception.click(
            handle_show_document_perception,
            inputs=[document_selector],
            outputs=[document_perception],
        )
        delete_document.click(
            handle_delete_document,
            inputs=[collection_name, document_selector],
            outputs=[
                document_catalog,
                document_selector,
                catalog_status,
                document_perception,
            ],
        )
        submit.click(handle_ask, inputs=event_inputs, outputs=event_outputs)
        question.submit(handle_ask, inputs=event_inputs, outputs=event_outputs)
        new_conversation.click(
            handle_new_conversation,
            inputs=None,
            outputs=[question, *event_outputs],
        )
        refresh_learning.click(
            handle_refresh_learning,
            outputs=[learning_overview, learning_suggestions, learning_records, learning_status],
        )
        save_note.click(
            handle_save_note,
            inputs=[note_content, note_document_id],
            outputs=[
                note_content,
                learning_overview,
                learning_suggestions,
                learning_records,
                learning_status,
            ],
        )
        save_concept.click(
            handle_save_concept,
            inputs=[concept_name, concept_summary, concept_understanding],
            outputs=[
                concept_name,
                concept_summary,
                concept_understanding,
                learning_overview,
                learning_suggestions,
                learning_records,
                learning_status,
                concept_review,
            ],
        )
        show_concept_review.click(
            handle_show_concept_review,
            outputs=[concept_review],
        )
        preview_memory.click(
            handle_preview_learning_memory,
            inputs=[memory_cutoff, memory_record_types],
            outputs=[memory_preview, memory_maintenance_status],
        )
        draft_consolidation.click(
            handle_draft_episode_consolidation,
            inputs=[memory_cutoff],
            outputs=[
                consolidation_draft,
                consolidation_sources,
                consolidation_source_ids,
                consolidation_status,
            ],
        )
        save_consolidation.click(
            handle_save_memory_consolidation,
            inputs=[consolidation_draft, consolidation_source_ids],
            outputs=[saved_consolidations, consolidation_status],
        )
        refresh_consolidations.click(
            handle_refresh_memory_consolidations,
            outputs=[saved_consolidations],
        )
        refresh_archive.click(
            handle_refresh_episode_archive,
            outputs=[
                archive_consolidation,
                archive_sources,
                archive_episode_ids,
                archived_episodes,
                restore_episode_id,
                archive_confirmation,
                archive_status,
            ],
        )
        archive_consolidation.change(
            handle_select_archive_consolidation,
            inputs=[archive_consolidation],
            outputs=[
                archive_sources,
                archive_episode_ids,
                archive_confirmation,
                archive_status,
            ],
        )
        archive_episode_ids.change(
            handle_archive_selection_change,
            outputs=[archive_confirmation],
        )
        archive_selected.click(
            handle_archive_selected_episodes,
            inputs=[archive_consolidation, archive_episode_ids, archive_confirmation],
            outputs=[
                archive_sources,
                archive_episode_ids,
                archived_episodes,
                restore_episode_id,
                archive_confirmation,
                learning_records,
                archive_status,
                question,
                answer,
                citations,
                question_status,
            ],
        )
        restore_episode.click(
            handle_restore_archived_episode,
            inputs=[restore_episode_id, archive_consolidation],
            outputs=[
                archive_sources,
                archive_episode_ids,
                archived_episodes,
                restore_episode_id,
                archive_confirmation,
                learning_records,
                archive_status,
            ],
        )
        export_report.click(
            handle_export_report,
            outputs=[report_file, learning_status],
        )
        demo.load(
            handle_refresh_collections,
            inputs=[collection_name],
            outputs=[collection_name, collection_status],
        )
        demo.unload(handle_unload)
    return demo
