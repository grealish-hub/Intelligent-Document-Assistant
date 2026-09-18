"""Gradio 最小问答界面的会话管理与展示适配。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Callable

from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    QuestionAnswerAppConfig,
)
from app.indexing_service import DocumentIndexingResult, DocumentIndexingService
from app.learning_service import LearningService
from app.rag import IndexedDocument
from app.question_service import QuestionAnswerResult, QuestionAnswerService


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
def build_web_config(collection_name: str) -> QuestionAnswerAppConfig:
    """把界面中的集合名转换为问答应用配置。"""
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Chroma 集合名不能为空。")

    # 只传一个字段,其他字段使用默认值
    return QuestionAnswerAppConfig(collection_name=collection_name.strip())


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
    session_hash: str,
    services: SessionQuestionAnswerServices,
) -> tuple[str, str, str]:
    """执行一次界面问答，并返回答案、引用和状态展示文本。"""
    config = build_web_config(collection_name)
    result = services.get_or_create(session_hash, config).ask(question)
    if result.episode_id is None:
        status = "本轮未启用情景记忆保存。"
    else:
        status = f"本轮问答已保存为情景记忆，ID={result.episode_id}。"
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


def index_uploaded_markdown(
    uploaded_path: str | None,
    collection_name: str,
    indexing_service_factory: Callable[
        [DocumentIndexingAppConfig], DocumentIndexingService
    ],
) -> tuple[str, str]:
    """为界面上传事件创建索引服务并返回同步后的集合名。"""
    if uploaded_path is None:
        raise ValueError("请先上传一个 Markdown 文件。")
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Chroma 集合名不能为空。")
    config = DocumentIndexingAppConfig(collection_name=collection_name.strip())
    result = indexing_service_factory(config).index_uploaded_markdown(uploaded_path)
    return config.collection_name, format_indexing_result(result)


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
    return overview, suggestion_text, "\n".join(record_lines)


def get_learning_center(
    learning_service_factory: Callable[[LearningAppConfig], LearningService],
) -> tuple[str, str, str]:
    """创建学习服务并读取当前持久化学习状态。"""
    return format_learning_center(learning_service_factory(LearningAppConfig()))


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
