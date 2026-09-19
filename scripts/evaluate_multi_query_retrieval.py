"""以 RRF 融合评测指定 Chroma 集合的多查询检索。"""

from __future__ import annotations

import argparse
from pathlib import Path

from langchain_core.documents import Document

from app.models import get_chat_model, get_embeddings
from app.multi_query_retriever import MultiQueryRetriever
from app.query_expansion import MultiQueryExpander
from app.rag import DocumentRAG
from app.retrieval_evaluation import (
    evaluate_retrieval,
    format_retrieval_evaluation,
    load_retrieval_evaluation_cases,
)


class RRFEvaluationRetriever:
    """把 RRF 候选适配为现有评测规则，并保留扩展查询供报告展示。"""

    def __init__(self, retriever: MultiQueryRetriever, rrf_k: int) -> None:
        self._retriever = retriever
        self._rrf_k = rrf_k
        self.expanded_queries: dict[str, tuple[str, ...]] = {}

    def retrieve_with_scores(
        self,
        question: str,
        *,
        k: int,
    ) -> list[tuple[Document, float]]:
        expanded_queries, candidates = self._retriever.retrieve_with_rrf_details(
            question,
            final_k=k,
            rrf_k=self._rrf_k,
        )
        self.expanded_queries[question] = expanded_queries
        return [(candidate.document, candidate.rrf_score) for candidate in candidates]


def parse_arguments() -> argparse.Namespace:
    """读取 MQE、RRF 与基础检索评测所需的配置。"""
    parser = argparse.ArgumentParser(description="评测 RRF 多查询检索的 Recall@K。")
    parser.add_argument("benchmark_path", type=Path, help="人工标注题集 JSON 文件。")
    parser.add_argument("--collection-name", required=True, help="已有 Chroma 集合名。")
    parser.add_argument("--persist-directory", default="data/chroma")
    parser.add_argument("--k", type=int, default=3, help="最终 Top-K，默认为 3。")
    parser.add_argument(
        "--per-query-k",
        type=int,
        default=10,
        help="每条原始或扩展查询的候选数，默认为 10。",
    )
    parser.add_argument(
        "--query-count",
        type=int,
        default=3,
        help="模型生成的扩展查询数量，默认为 3。",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF 平滑常数，默认为 60。",
    )
    return parser.parse_args()


def main() -> None:
    """执行真实 MQE 与 RRF 检索；不写入 Chroma 或 SQLite。"""
    arguments = parse_arguments()
    cases = load_retrieval_evaluation_cases(arguments.benchmark_path)
    rag = DocumentRAG(
        get_embeddings(),
        persist_directory=arguments.persist_directory,
        collection_name=arguments.collection_name,
    )
    retriever = MultiQueryRetriever(
        rag,
        MultiQueryExpander(get_chat_model(), query_count=arguments.query_count),
        per_query_k=arguments.per_query_k,
    )
    evaluation_retriever = RRFEvaluationRetriever(retriever, arguments.rrf_k)
    results = evaluate_retrieval(evaluation_retriever, cases, k=arguments.k)
    print(format_retrieval_evaluation(results, value_label="rrf_score"))
    print("\n模型生成的扩展查询：")
    for case in cases:
        print(f"- {case.identifier}")
        for index, query in enumerate(
            evaluation_retriever.expanded_queries[case.question],
            start=1,
        ):
            print(f"  {index}. {query}")


if __name__ == "__main__":
    main()
