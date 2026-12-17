"""原生 Markdown 文档索引的应用服务。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sqlite3

from langchain_core.documents import Document

from app.documents.processor import DocumentProcessor, MarkdownSplitMode
from app.learning import LearningService
from app.memory import DocumentPerception, LearningProgress
from app.retrieval.retrievers import (
    ChromaVectorRetriever,
    DeletedIndexedDocument,
    IndexedDocument,
)


@dataclass(frozen=True, slots=True)
class DocumentIndexingResult:
    """一次文档索引完成后供调用方展示的稳定结果。"""

    document_id: str
    source_file: str
    stored_path: Path
    structure_mode: str
    chunk_count: int
    indexed_count: int
    perception: DocumentPerception | None
    progress: LearningProgress | None
    memory_warning: str | None


@dataclass(frozen=True, slots=True)
class DocumentDeletionResult:
    """删除索引文档后的向量库结果与上传副本清理结果。"""

    document_id: str
    chunk_count: int
    deleted_upload_paths: tuple[Path, ...]
    cleanup_warning: str | None


class DocumentIndexingService:
    """组合 Markdown 处理、Chroma 写入与文档感知记忆记录。"""

    def __init__(
        self,
        processor: DocumentProcessor,
        vector_retriever: ChromaVectorRetriever,
        learning_service: LearningService,
    ) -> None:
        """注入各层已经配置好的依赖，避免在服务中读取环境变量。"""
        self._processor = processor
        self._vector_retriever = vector_retriever
        self._learning_service = learning_service

    def index_markdown(
        self,
        markdown_path: str | Path,
        *,
        split_mode: MarkdownSplitMode = "markdown_headings",
    ) -> DocumentIndexingResult:
        """切分原生 Markdown、写入 Chroma，并尽力记录感知记忆。

        Chroma 是本方法的主结果。若索引已成功而 SQLite 感知记录失败，
        返回结果会携带 ``memory_warning``，而不会把主索引误报为失败。
        """
        if split_mode not in ("markdown_headings", "plain_text"):
            raise ValueError(
                "split_mode 必须是 markdown_headings 或 plain_text。"
            )

        path = Path(markdown_path)
        documents = self._processor.process_markdown_file(
            path,
            split_mode=split_mode,
        )
        metadata = _get_shared_metadata(documents)
        indexed_count = self._vector_retriever.index_documents(documents)
        if indexed_count != len(documents):
            raise RuntimeError("向量库返回的索引数量与待写入文本块数量不一致。")

        try:
            perception = self._learning_service.record_document_perception(
                documents,
                path,
            )
            progress = self._learning_service.get_progress()
        except (OSError, sqlite3.Error, TypeError, ValueError) as error:
            perception = None
            progress = None
            memory_warning = f"索引已完成，但文档感知记忆保存失败：{error}"
        else:
            memory_warning = None

        return DocumentIndexingResult(
            document_id=metadata["document_id"],
            source_file=metadata["source_file"],
            stored_path=path.resolve(),
            structure_mode=metadata["structure_mode"],
            chunk_count=len(documents),
            indexed_count=indexed_count,
            perception=perception,
            progress=progress,
            memory_warning=memory_warning,
        )

    def index_uploaded_markdown(
        self,
        uploaded_path: str | Path,
        *,
        split_mode: MarkdownSplitMode = "markdown_headings",
        upload_directory: str | Path = "data/uploaded_markdown",
    ) -> DocumentIndexingResult:
        """持久化浏览器临时上传文件后，按用户选择的模式索引 Markdown。"""
        if split_mode not in ("markdown_headings", "plain_text"):
            raise ValueError(
                "split_mode 必须是 markdown_headings 或 plain_text。"
            )
        stored_path = self.stage_uploaded_markdown(
            uploaded_path,
            upload_directory=upload_directory,
        )
        return self.index_markdown(stored_path, split_mode=split_mode)

    @staticmethod
    def stage_uploaded_markdown(
        uploaded_path: str | Path,
        *,
        upload_directory: str | Path = "data/uploaded_markdown",
    ) -> Path:
        """把临时上传的 Markdown 保存到由内容哈希隔离的稳定目录。"""
        source_path = Path(uploaded_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"找不到上传的 Markdown 文件：{source_path}")
        if source_path.suffix.lower() != ".md":
            raise ValueError(f"仅支持 Markdown 文件，当前文件为：{source_path.name}")

        content = source_path.read_bytes()
        content_hash = hashlib.sha256(content).hexdigest()[:16]
        target_directory = Path(upload_directory) / f"doc_{content_hash}"
        target_path = target_directory / source_path.name
        target_directory.mkdir(parents=True, exist_ok=True)
        # 只在文件不存在时才写入,避免重复索引
        if not target_path.exists():
            target_path.write_bytes(content)
        return target_path

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int = 3,
    ) -> list[tuple[Document, float]]:
        """为命令行验收保留底层索引的只读检索能力。"""
        return self._vector_retriever.retrieve_with_scores(question, k=k)

    def list_indexed_documents(self) -> list[IndexedDocument]:
        """读取当前集合的文档目录，不访问学习记录或模型。"""
        return self._vector_retriever.list_indexed_documents()

    def delete_document(
        self,
        document_id: str,
        *,
        upload_directory: str | Path = "data/uploaded_markdown",
    ) -> DocumentDeletionResult:
        """删除向量块，并清理同一浏览器上传文档的稳定副本。

        仅清理由 ``stage_uploaded_markdown`` 创建、且目录名与 document_id
        一致的文件；其他本地 Markdown 只删索引，不触碰原文件。
        """
        deleted = self._vector_retriever.delete_document(document_id)
        deleted_paths: list[Path] = []
        warnings: list[str] = []
        for source_path in deleted.source_paths:
            try:
                check_references = getattr(self._vector_retriever, 'source_referenced_elsewhere', None)
                if check_references is not None and check_references(source_path):
                    continue
                removed = self._delete_uploaded_source(
                    source_path,
                    document_id=deleted.document_id,
                    upload_directory=upload_directory,
                )
            except Exception as error:
                warnings.append(f"{source_path.name} 清理失败：{error}")
            else:
                if removed:
                    deleted_paths.append(source_path)

        return DocumentDeletionResult(
            document_id=deleted.document_id,
            chunk_count=deleted.chunk_count,
            deleted_upload_paths=tuple(deleted_paths),
            cleanup_warning="；".join(warnings) or None,
        )

    @staticmethod
    def _delete_uploaded_source(
        source_path: Path, # 待删除文件路径
        *,
        document_id: str,
        upload_directory: str | Path, # 上传目录根路径
    ) -> bool:
        """安全删除一个由上传暂存机制创建的 Markdown 文件。"""
        upload_root = Path(upload_directory).resolve()
        candidate = source_path.resolve()
        try:
            # 防止路径穿越攻击或误删系统文件
            candidate.relative_to(upload_root) # 尝试计算待删除文件的相对路径，若失败则不是上传目录下的文件
        except ValueError:
            return False
        if candidate.parent.name != document_id or candidate.suffix.lower() != ".md":
            return False
        if not candidate.is_file(): # 应对并发删除请求,确保删除时文件存在
            return False

        candidate.unlink() # 删除文件本身
        # 暂存目录按内容哈希隔离；仅在确实为空时移除，不递归删除其他文件。
        try:
            candidate.parent.rmdir()
        except OSError:
            pass
        return True


def _get_shared_metadata(documents: list[Document]) -> dict[str, str]:
    """读取并校验同一批文本块共享的展示 metadata。"""
    if not documents:
        raise ValueError("没有可索引的文本块。")

    required_fields = ("document_id", "source_file", "structure_mode")
    metadata: dict[str, str] = {}
    for field_name in required_fields:
        value = documents[0].metadata.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"文本块 metadata 中的 {field_name} 必须是非空字符串。")
        metadata[field_name] = value

    for document in documents[1:]:
        for field_name, expected_value in metadata.items():
            if document.metadata.get(field_name) != expected_value:
                raise ValueError("待索引的文本块必须全部来自同一份文档。")
    return metadata
