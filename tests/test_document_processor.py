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
    test_markdown_structure_analysis()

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
        file_analysis = processor.analyze_markdown_file(markdown_path)
        assert file_analysis.heading_count == 3
        assert file_analysis.recommended_mode == "markdown_headings"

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
            split_mode="plain_text",
        )
        assert all(
            chunk.metadata["structure_mode"] == "plain_text"
            for chunk in plain_text_chunks
        )
        assert all(
            chunk.metadata["section_path"] == "无标题正文"
            for chunk in plain_text_chunks
        )

        try:
            processor.process_markdown_file(
                markdown_path,
                split_mode="unsupported",  # type: ignore[arg-type]
            )
        except ValueError as error:
            assert str(error) == (
                "split_mode 必须是 markdown_headings 或 plain_text。"
            )
        else:
            raise AssertionError("不支持的切分模式应被拒绝。")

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


def test_markdown_structure_analysis() -> None:
    """验证结构分析能识别有效标题并对边界情况给出稳定建议。"""
    analyze = DocumentProcessor.analyze_markdown_structure

    clear_structure = analyze(
        """# Transformer

Transformer 是一种序列建模架构。

## 注意力机制

注意力机制会为输入中的不同信息分配不同权重。

## 位置编码

位置编码为输入提供位置信息。
"""
    )
    assert clear_structure.heading_count == 3
    assert clear_structure.heading_levels == (1, 2, 2)
    assert clear_structure.non_empty_section_count == 3
    assert clear_structure.recommended_mode == "markdown_headings"
    assert "建议按 Markdown 标题切分" in clear_structure.recommendation_reason

    code_fence_structure = analyze(
        """# 概览

这里是概览正文。

```markdown
## 代码示例中的假标题
```

## 详情

这里是详情正文。
"""
    )
    assert code_fence_structure.heading_count == 2
    assert code_fence_structure.heading_levels == (1, 2)
    assert code_fence_structure.recommended_mode == "markdown_headings"

    no_heading_structure = analyze("这里是普通正文，没有标题标记。\n仍然是正文。")
    assert no_heading_structure.heading_count == 0
    assert no_heading_structure.heading_levels == ()
    assert no_heading_structure.recommended_mode == "plain_text"
    assert "未检测到有效的 Markdown 标题" in no_heading_structure.recommendation_reason

    malformed_heading_structure = analyze(
        """####### 超过六级的标题
##标题前缺少空格
    # 缩进超过三级的标题
这几行都不应被识别为 ATX 标题。
"""
    )
    assert malformed_heading_structure.heading_count == 0
    assert malformed_heading_structure.recommended_mode == "plain_text"

    single_heading_structure = analyze("# 单个标题\n\n标题下有正文。")
    assert single_heading_structure.heading_count == 1
    assert single_heading_structure.non_empty_section_count == 1
    assert single_heading_structure.recommended_mode == "plain_text"

    empty_structure = analyze(" \n\t")
    assert empty_structure.heading_count == 0
    assert empty_structure.recommended_mode == "plain_text"
    assert "内容为空" in empty_structure.recommendation_reason

    try:
        analyze(None)  # type: ignore[arg-type]
    except TypeError as error:
        assert str(error) == "markdown 必须是字符串。"
    else:
        raise AssertionError("非字符串 Markdown 输入应被拒绝。")


if __name__ == "__main__":
    main()
