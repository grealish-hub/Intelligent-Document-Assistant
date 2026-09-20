"""离线验证向量和 BM25 候选的双路 RRF 融合。"""

from __future__ import annotations

from langchain_core.documents import Document

from app.retrieval.retrievers import HybridRRFRetriever


class FakeRetriever:
    """返回固定排名的候选，不访问 Chroma、模型或网络。"""

    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self._results = results

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]:
        assert question == "测试问题"
        return self._results[:k]


def make_document(chunk_index: int, content: str) -> Document:
    """构造带稳定候选 ID 的最小文本块。"""
    return Document(
        page_content=content,
        metadata={"document_id": "doc_test", "chunk_index": chunk_index},
    )


def main() -> None:
    """验证双路均出现的候选获得 RRF 累积分数。"""
    vector_first = make_document(1, "向量首位干扰")
    target = make_document(2, "两路共同目标")
    bm25_second = make_document(3, "BM25 次位干扰")
    retriever = HybridRRFRetriever(
        FakeRetriever([(vector_first, 0.1), (target, 0.2)]),
        FakeRetriever([(target, 10.0), (bm25_second, 9.0)]),
        per_source_k=2,
        rrf_k=60,
    )

    candidates = retriever.retrieve_with_details("测试问题", final_k=3)
    assert candidates[0].document == target
    assert candidates[0].source_ranks == {"vector": 2, "bm25": 1}
    assert candidates[0].rrf_score > candidates[1].rrf_score
    assert retriever.retrieve_with_scores("测试问题", k=1) == [
        (target, candidates[0].rrf_score)
    ]

    try:
        HybridRRFRetriever(FakeRetriever([]), FakeRetriever([]), per_source_k=0)
    except ValueError as error:
        assert str(error) == "per_source_k 必须大于 0。"
    else:
        raise AssertionError("无效的候选深度应被拒绝。")

    print("双路 RRF 混合检索离线测试通过。")


if __name__ == "__main__":
    main()
