"""RAG 工作流可替换检索器的最小接口。"""

from __future__ import annotations

from typing import Protocol

from langchain_core.documents import Document


class DocumentRetriever(Protocol):
    """向 RAG 工作流提供 Top-K 文本块的最小检索契约。"""

    def retrieve(self, question: str, k: int = 5) -> list[Document]: ...


class ScoredDocumentRetriever(DocumentRetriever, Protocol):
    """额外暴露排序分数的检索契约，供评测与融合算法使用。"""

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]: ...
