"""离线验证原生 Markdown 文件的切分和索引接口契约。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from app.documents import DocumentProcessor, MarkdownChunkConfig
from app.retrieval.retrievers import ChromaVectorRetriever


class RecordingVectorStore:
    """记录索引调用的向量库替身，不产生真实向量或文件。"""

    def __init__(self) -> None:
        self.deleted_filters: list[dict[str, str]] = []
        self.added_documents: list[Document] = []
        self.added_ids: list[str] = []

    def delete(self, where: dict[str, str]) -> None:
        """记录按文档 ID 清理旧块的调用。"""
        self.deleted_filters.append(where)

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        """记录待写入的文本块和稳定块 ID。"""
        self.added_documents = documents
        self.added_ids = ids


def main() -> None:
    """验证原生 Markdown 的标题切分、降级切分和索引兼容性。"""
    markdown = """# Transformer

Transformer 是一种序列建模架构。

## 注意力机制

注意力机制会为输入中的不同信息分配不同权重。

## 位置编码

位置编码为不具备天然顺序感知能力的模型提供位置信息。
"""

    with TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        markdown_path = temporary_path / "transformer.md"
        markdown_path.write_text(markdown, encoding="utf-8")
        processor = DocumentProcessor(
            chunk_config=MarkdownChunkConfig(chunk_size=200, chunk_overlap=20)
        )

        heading_chunks = processor.process_markdown_file(markdown_path)
        repeated_chunks = processor.process_markdown_file(markdown_path)

        assert heading_chunks
        assert all(
            chunk.metadata["structure_mode"] == "markdown_headings"
            for chunk in heading_chunks
        )
        assert any(
            chunk.metadata["section_path"] == "Transformer > 注意力机制"
            for chunk in heading_chunks
        )
        assert {chunk.metadata["document_id"] for chunk in heading_chunks} == {
            chunk.metadata["document_id"] for chunk in repeated_chunks
        }
        assert all(
            chunk.metadata["source_file"] == "transformer.md"
            for chunk in heading_chunks
        )
        assert [chunk.metadata["chunk_index"] for chunk in heading_chunks] == list(
            range(len(heading_chunks))
        )

        plain_text_chunks = processor.process_markdown_file(
            markdown_path,
            use_markdown_headings=False,
        )
        assert all(
            chunk.metadata["structure_mode"] == "plain_text"
            for chunk in plain_text_chunks
        )
        assert all(
            chunk.metadata["section_path"] == "无标题正文"
            for chunk in plain_text_chunks
        )

        recording_store = RecordingVectorStore()
        vector_retriever = object.__new__(ChromaVectorRetriever)
        vector_retriever.vector_store = recording_store
        indexed_count = vector_retriever.index_documents(heading_chunks)
        document_id = heading_chunks[0].metadata["document_id"]
        assert indexed_count == len(heading_chunks)
        assert recording_store.deleted_filters == [{"document_id": document_id}]
        assert recording_store.added_documents == heading_chunks
        assert recording_store.added_ids == [
            f"{document_id}_chunk_{chunk.metadata['chunk_index']}"
            for chunk in heading_chunks
        ]

        wrong_suffix_path = temporary_path / "transformer.txt"
        wrong_suffix_path.write_text(markdown, encoding="utf-8")
        try:
            processor.process_markdown_file(wrong_suffix_path)
        except ValueError as error:
            assert str(error) == "仅支持 Markdown 文件，当前文件为：transformer.txt"
        else:
            raise AssertionError("非 Markdown 文件应被拒绝。")

        empty_path = temporary_path / "empty.md"
        empty_path.write_text("\n\t", encoding="utf-8")
        try:
            processor.process_markdown_file(empty_path)
        except ValueError as error:
            assert str(error) == "Markdown 文件中没有可用于切分的正文内容。"
        else:
            raise AssertionError("空 Markdown 文件应被拒绝。")

    print("原生 Markdown 文件处理与索引接口测试通过。")


if __name__ == "__main__":
    main()
