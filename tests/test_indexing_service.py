"""离线验证原生 Markdown 索引应用服务。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from app.documents import DocumentIndexingService
from app.memory import DocumentPerception, LearningProgress
from app.retrieval.retrievers import DeletedIndexedDocument, IndexedDocument


class FakeProcessor:
    """返回预先构造的文档块，并记录切分参数。"""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.last_path: Path | None = None
        self.last_split_mode: str | None = None

    def process_markdown_file(
        self,
        markdown_path: Path,
        *,
        split_mode: str,
    ) -> list[Document]:
        self.last_path = markdown_path
        self.last_split_mode = split_mode
        for document in self.documents:
            document.metadata["structure_mode"] = split_mode
        return self.documents


class FakeVectorRetriever:
    """记录写入内容，不创建真实向量库。"""

    def __init__(self) -> None:
        self.indexed_documents: list[Document] = []

    def index_documents(self, documents: list[Document]) -> int:
        self.indexed_documents = documents
        return len(documents)

    def retrieve_with_scores(
        self,
        question: str,
        k: int,
    ) -> list[tuple[Document, float]]:
        return [(self.indexed_documents[0], 0.12)][:k]

    def list_indexed_documents(self) -> list[IndexedDocument]:
        return [IndexedDocument("doc_test", "知识点.md", len(self.indexed_documents))]

    def delete_document(self, document_id: str) -> DeletedIndexedDocument:
        assert document_id == "doc_test"
        return DeletedIndexedDocument("doc_test", len(self.indexed_documents), ())


class FakeLearningService:
    """返回固定感知结果与进度，不访问 SQLite。"""

    def __init__(self, perception: DocumentPerception, progress: LearningProgress) -> None:
        self.perception = perception
        self.progress = progress
        self.recorded_documents: list[Document] = []
        self.recorded_path: Path | None = None

    def record_document_perception(
        self,
        documents: list[Document],
        markdown_path: Path,
    ) -> DocumentPerception:
        self.recorded_documents = documents
        self.recorded_path = markdown_path
        return self.perception

    def get_progress(self) -> LearningProgress:
        return self.progress


def main() -> None:
    """验证正常索引结果、记忆警告和检索转发。"""
    with TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        markdown_path = temporary_path / "知识点.md"
        markdown_path.write_text("# 知识点", encoding="utf-8")
        documents = [
            Document(
                page_content="HashMap 的链表达到阈值后会树化。",
                metadata={
                    "document_id": "doc_test",
                    "source_file": "知识点.md",
                    "structure_mode": "markdown_headings",
                    "section_path": "知识点",
                    "chunk_index": 0,
                },
            )
        ]
        perception = DocumentPerception(
            document_id="doc_test",
            source_file="知识点.md",
            file_format="md",
            file_size_bytes=markdown_path.stat().st_size,
            structure_mode="markdown_headings",
            table_count=0,
            image_count=0,
            created_at=datetime.now(timezone.utc),
        )
        progress = LearningProgress(1, 2, 3, 4)
        processor = FakeProcessor(documents)
        vector_retriever = FakeVectorRetriever()
        learning_service = FakeLearningService(perception, progress)
        service = DocumentIndexingService(
            processor,
            vector_retriever,
            learning_service,
        )  # type: ignore[arg-type]

        result = service.index_markdown(markdown_path)
        assert result.document_id == "doc_test"
        assert result.source_file == "知识点.md"
        assert result.stored_path == markdown_path.resolve()
        assert result.chunk_count == 1
        assert result.indexed_count == 1
        assert result.perception == perception
        assert result.progress == progress
        assert result.memory_warning is None
        assert processor.last_path == markdown_path
        assert processor.last_split_mode == "markdown_headings"
        assert vector_retriever.indexed_documents == documents
        assert learning_service.recorded_documents == documents
        assert learning_service.recorded_path == markdown_path
        assert service.retrieve_with_scores("树化阈值", k=1)[0][1] == 0.12

        staged_result = service.index_uploaded_markdown(
            markdown_path,
            upload_directory=temporary_path / "uploads",
        )
        assert processor.last_split_mode == "markdown_headings"
        assert staged_result.stored_path.name == "知识点.md"
        assert staged_result.stored_path.parent.name.startswith("doc_")
        assert staged_result.stored_path.read_text(encoding="utf-8") == "# 知识点"

        plain_staged_result = service.index_uploaded_markdown(
            markdown_path,
            split_mode="plain_text",
            upload_directory=temporary_path / "plain_uploads",
        )
        assert processor.last_split_mode == "plain_text"
        assert plain_staged_result.structure_mode == "plain_text"

        try:
            service.index_markdown(
                markdown_path,
                split_mode="unsupported",  # type: ignore[arg-type]
            )
        except ValueError as error:
            assert str(error) == (
                "split_mode 必须是 markdown_headings 或 plain_text。"
            )
        else:
            raise AssertionError("索引服务应拒绝不支持的切分模式。")

        assert service.list_indexed_documents() == [
            IndexedDocument("doc_test", "知识点.md", 1)
        ]
        deletion = service.delete_document("doc_test")
        assert deletion.chunk_count == 1
        assert deletion.deleted_upload_paths == ()

        staged_upload = temporary_path / "uploads" / "doc_test" / "知识点.md"
        staged_upload.parent.mkdir(parents=True)
        staged_upload.write_text("# 临时上传", encoding="utf-8")
        assert DocumentIndexingService._delete_uploaded_source(
            staged_upload,
            document_id="doc_test",
            upload_directory=temporary_path / "uploads",
        )
        assert not staged_upload.exists()
        assert not staged_upload.parent.exists()

        class FailingLearningService(FakeLearningService):
            def record_document_perception(
                self,
                documents: list[Document],
                markdown_path: Path,
            ) -> DocumentPerception:
                raise OSError("测试用 SQLite 不可写")

        warning_service = DocumentIndexingService(
            processor,
            vector_retriever,
            FailingLearningService(perception, progress),  # type: ignore[arg-type]
        )
        warning_result = warning_service.index_markdown(markdown_path)
        assert warning_result.indexed_count == 1
        assert warning_result.perception is None
        assert warning_result.progress is None
        assert warning_result.memory_warning == (
            "索引已完成，但文档感知记忆保存失败：测试用 SQLite 不可写"
        )

    print("文档索引应用服务离线测试通过。")


if __name__ == "__main__":
    main()
