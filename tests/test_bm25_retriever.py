"""离线验证 Chroma 文本块读取与中文 BM25 检索。"""

from __future__ import annotations

from langchain_core.documents import Document

from app.retrieval.retrievers import (
    ChromaVectorRetriever,
    ChineseBM25Retriever,
    tokenize_chinese_text,
)


class FakeVectorStore:
    """提供固定 Chroma get() 结果，不访问磁盘或 Embedding。"""

    def __init__(self) -> None:
        self.include: list[str] | None = None

    def get(self, *, include: list[str]) -> dict[str, list[object]]:
        self.include = include
        return {
            "documents": ["第二块", "第一块"],
            "metadatas": [
                {"document_id": "doc_test", "chunk_index": 1, "section_path": "乙"},
                {"document_id": "doc_test", "chunk_index": 0, "section_path": "甲"},
            ],
        }


def main() -> None:
    """验证只读加载、中文词项和 BM25 分数排序。"""
    vector_store = FakeVectorStore()
    vector_retriever = object.__new__(ChromaVectorRetriever)
    vector_retriever.vector_store = vector_store
    loaded_chunks = vector_retriever.load_indexed_chunks()
    assert vector_store.include == ["documents", "metadatas"]
    assert [chunk.metadata["chunk_index"] for chunk in loaded_chunks] == [0, 1]

    target = Document(
        page_content="太阳病脉浮紧，发热，身无汗，自衄者愈。",
        metadata={"document_id": "doc_test", "chunk_index": 10, "section_path": "五二"},
    )
    decoy = Document(
        page_content="衄家不可发汗，汗出后脉急紧。",
        metadata={"document_id": "doc_test", "chunk_index": 9, "section_path": "九四"},
    )
    retriever = ChineseBM25Retriever([decoy, target])
    results = retriever.retrieve_with_scores("脉浮紧发热身无汗自发鼻衄", k=2)
    assert results[0][0].metadata["section_path"] == "五二"
    assert results[0][1] > results[1][1]
    assert {"衄", "自衄", "无汗", "浮紧"}.issubset(
        tokenize_chinese_text(target.page_content)
    )

    try:
        ChineseBM25Retriever([])
    except ValueError as error:
        assert str(error) == "BM25 至少需要一个文本块。"
    else:
        raise AssertionError("空文本块集合应被拒绝。")

    try:
        retriever.retrieve_with_scores("", k=1)
    except ValueError as error:
        assert str(error) == "问题不能为空。"
    else:
        raise AssertionError("空白问题应被拒绝。")

    print("中文 BM25 检索离线测试通过。")


if __name__ == "__main__":
    main()
