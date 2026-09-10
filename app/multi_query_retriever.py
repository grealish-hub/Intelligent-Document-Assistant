"""多查询扩展检索的编排层。"""

from dataclasses import dataclass, field

from langchain_core.documents import Document

from app.query_expansion import MultiQueryExpander
from app.rag import DocumentRAG


@dataclass
class RetrievalCandidate:
    """记录一个文本块在多路检索中的融合信息。"""

    document: Document
    best_distance: float
    rrf_score: float = 0.0
    matched_queries: list[str] = field(default_factory=list)


class MultiQueryRetriever:
    """执行原始查询和扩展查询，并合并候选文本块。"""

    def __init__(
        self,
        rag: DocumentRAG,
        expander: MultiQueryExpander,
        per_query_k: int = 10,
    ) -> None:
        """
        初始化多查询检索器。

        Args:
            rag: 文档 RAG 实例，用于执行向量检索。
            expander: 查询扩展器，用于将原始问题扩展为多个检索查询。
            per_query_k: 每个查询返回的候选文本块数量，默认为 10。
        """
        if per_query_k < 1:
            raise ValueError("per_query_k 必须大于 0。")

        self.rag = rag
        self.expander = expander
        self.per_query_k = per_query_k

    def retrieve(self, question: str, final_k: int = 10) -> list[Document]:
        """执行多查询检索，只返回候选文本块。"""
        return [
            document
            for document, _score in self.retrieve_with_scores(
                question,
                final_k=final_k,
            )
        ]

    def retrieve_with_scores(
        self,
        question: str,
        final_k: int = 10,
    ) -> list[tuple[Document, float]]:
        """执行多查询检索，去重后返回距离最小的候选块。

        Args:
            question: 原始问题。
            final_k: 最终返回的候选文本块数量，默认为 10。

        Returns:
            list[tuple[Document, float]]: 包含最终返回的候选文本块的列表.
        """
        question = question.strip()
        if not question:
            raise ValueError("原始问题不能为空。")
        if final_k < 1:
            raise ValueError("final_k 必须大于 0。")

        expanded_queries = self.expander.expand(question)
        all_queries = [question, *expanded_queries]

        candidates: dict[
            tuple[str, int],
            tuple[Document, float],
        ] = {}

        for query in all_queries:
            results = self.rag.retrieve_with_scores(
                query,
                k=self.per_query_k,
            )

            for document, distance in results:
                document_id = document.metadata.get("document_id")
                chunk_index = document.metadata.get("chunk_index")

                if not isinstance(document_id, str) or not document_id:
                    raise ValueError("候选文本块缺少有效的 document_id。")
                if type(chunk_index) is not int:
                    raise ValueError("候选文本块缺少整数类型的 chunk_index。")

                candidate_key = (document_id, chunk_index)
                existing = candidates.get(candidate_key)

                if existing is None or distance < existing[1]:
                    candidates[candidate_key] = (document, distance)

        ranked_candidates = sorted(
            candidates.values(),
            key=lambda item: item[1],
        )

        return ranked_candidates[:final_k]
