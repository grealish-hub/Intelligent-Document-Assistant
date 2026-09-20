"""融合向量检索与 BM25 词法检索的离线 RRF 检索器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from langchain_core.documents import Document


class ScoredRetriever(Protocol):
    """混合检索需要的最小候选读取接口。"""

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]: ...


@dataclass
class HybridRetrievalCandidate:
    """记录一个块在向量和 BM25 两路中的名次与融合分数。"""

    document: Document
    rrf_score: float = 0.0
    source_ranks: dict[str, int] = field(default_factory=dict)


class HybridRRFRetriever:
    """以 Reciprocal Rank Fusion 融合固定问题的向量与 BM25 候选。"""

    def __init__(
        self,
        vector_retriever: ScoredRetriever,
        bm25_retriever: ScoredRetriever,
        *,
        per_source_k: int = 10, # 每路检索各自返回的候选数
        rrf_k: int = 60, # RRF 平滑常数
    ) -> None:
        if not isinstance(per_source_k, int) or isinstance(per_source_k, bool) or per_source_k < 1:
            raise ValueError("per_source_k 必须大于 0。")
        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k < 1:
            raise ValueError("rrf_k 必须大于 0。")
        self._vector_retriever = vector_retriever
        self._bm25_retriever = bm25_retriever
        self._per_source_k = per_source_k
        self._rrf_k = rrf_k

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]:
        """适配现有评测规则，返回按混合 RRF 分数排序的 Top-K。"""
        candidates = self.retrieve_with_details(question, final_k=k)
        return [(candidate.document, candidate.rrf_score) for candidate in candidates]

    def retrieve(self, question: str, k: int = 5) -> list[Document]:
        """返回融合排序后的文本块，兼容问答工作流的检索接口。"""
        return [document for document, _score in self.retrieve_with_scores(question, k=k)]

    def retrieve_with_details(
        self,
        question: str,
        *,
        final_k: int,
    ) -> list[HybridRetrievalCandidate]:
        """返回含两路名次的融合候选，供离线评测人工复查。"""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("问题不能为空。")
        if not isinstance(final_k, int) or isinstance(final_k, bool) or final_k < 1:
            raise ValueError("final_k 必须大于 0。")

        # 存储融合结果的候选字典
        candidates: dict[tuple[str, int], HybridRetrievalCandidate] = {}

        # 遍历两路检索器，合并候选并计算 RRF 分数
        for source_name, retriever in (
            ("vector", self._vector_retriever),
            ("bm25", self._bm25_retriever),
        ):
            source_keys: set[tuple[str, int]] = set()
            for rank, (document, _score) in enumerate(
                retriever.retrieve_with_scores(question, k=self._per_source_k),
                start=1,
            ):
                candidate_key = self._candidate_key(document)
                # 同路去重检测
                if candidate_key in source_keys:
                    raise ValueError(f"{source_name} 返回了重复的文本块：{candidate_key}")
                source_keys.add(candidate_key)

                candidate = candidates.get(candidate_key)
                if candidate is None:
                    candidate = HybridRetrievalCandidate(document=document)
                    candidates[candidate_key] = candidate
                    
                # RRF 分数累加
                candidate.rrf_score += 1 / (self._rrf_k + rank)
                candidate.source_ranks[source_name] = rank

        return sorted(
            candidates.values(),
            key=lambda candidate: (
                -candidate.rrf_score,
                min(candidate.source_ranks.values()),
                *self._candidate_key(candidate.document),
            ),
        )[:final_k]

    # 从 Document 的 metadata 中提取出一个唯一标识键
    @staticmethod
    def _candidate_key(document: Document) -> tuple[str, int]:
        document_id = document.metadata.get("document_id")
        chunk_index = document.metadata.get("chunk_index")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError("候选文本块缺少有效的 document_id。")
        if type(chunk_index) is not int:
            raise ValueError("候选文本块缺少整数类型的 chunk_index。")
        return document_id, chunk_index
