"""离线验证 RRF 如何合并原始查询与扩展查询的候选。"""

from __future__ import annotations

from langchain_core.documents import Document

from app.retrieval import MultiQueryRetriever


class FakeExpander:
    """返回固定扩展查询，不调用聊天模型。"""

    def expand(self, question: str) -> list[str]:
        assert question == "原始问题"
        return ["改写问题一", "改写问题二"]


class FakeScoredVectorRetriever:
    """按查询返回固定排名的候选，不访问 Chroma 或 Embedding。"""

    def __init__(self) -> None:
        self.target = Document("目标正文", metadata={"document_id": "doc", "chunk_index": 1})
        self.first = Document("首轮干扰", metadata={"document_id": "doc", "chunk_index": 2})
        self.second = Document("第二轮干扰", metadata={"document_id": "doc", "chunk_index": 3})
        self.third = Document("第三轮干扰", metadata={"document_id": "doc", "chunk_index": 4})

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]:
        results = {
            "原始问题": [(self.target, 0.10), (self.first, 0.12)],
            "改写问题一": [(self.second, 0.05), (self.target, 0.20)],
            "改写问题二": [(self.third, 0.03), (self.target, 0.30)],
        }[question]
        return results[:k]


def main() -> None:
    """验证多次被不同查询召回的目标会因 RRF 排到首位。"""
    retriever = MultiQueryRetriever(
        FakeScoredVectorRetriever(),
        FakeExpander(),
        per_query_k=2,
    )  # type: ignore[arg-type]
    expanded_queries, candidates = retriever.retrieve_with_rrf_details(
        "原始问题",
        final_k=4,
        rrf_k=60,
    )

    assert expanded_queries == ("改写问题一", "改写问题二")
    assert candidates[0].document.page_content == "目标正文"
    assert candidates[0].matched_queries == ["原始问题", "改写问题一", "改写问题二"]
    assert candidates[0].rrf_score > candidates[1].rrf_score
    assert retriever.retrieve_with_rrf("原始问题", final_k=1)[0].document == candidates[0].document

    try:
        retriever.retrieve_with_rrf("原始问题", rrf_k=0)
    except ValueError as error:
        assert str(error) == "rrf_k 必须大于 0。"
    else:
        raise AssertionError("无效的 rrf_k 应被拒绝。")

    print("RRF 多查询检索离线测试通过。")


if __name__ == "__main__":
    main()
