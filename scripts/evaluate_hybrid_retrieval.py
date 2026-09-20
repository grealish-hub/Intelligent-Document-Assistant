"""以 RRF 融合向量与 BM25，执行只读离线检索评测。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.models import get_embeddings
from app.retrieval.retrievers import (
    ChromaVectorRetriever,
    ChineseBM25Retriever,
    HybridRRFRetriever,
)
from app.retrieval import (
    evaluate_retrieval,
    format_retrieval_evaluation,
    load_retrieval_evaluation_cases,
)


def parse_arguments() -> argparse.Namespace:
    """读取双路候选深度、RRF 参数与评测范围。"""
    parser = argparse.ArgumentParser(description="评测向量与 BM25 的双路 RRF 融合检索。")
    parser.add_argument("benchmark_path", type=Path, help="人工标注题集 JSON 文件。")
    parser.add_argument("--collection-name", required=True, help="已有 Chroma 集合名。")
    parser.add_argument("--persist-directory", default="data/chroma")
    parser.add_argument("--k", type=int, default=3, help="最终 Top-K，默认为 3。")
    parser.add_argument(
        "--per-source-k",
        type=int,
        default=10,
        help="向量和 BM25 各自提供的候选数，默认为 10。",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF 平滑常数，默认为 60。",
    )
    return parser.parse_args()


def main() -> None:
    """加载同一集合的两路候选并评测，不写入 Chroma 或 SQLite。"""
    arguments = parse_arguments()
    cases = load_retrieval_evaluation_cases(arguments.benchmark_path)
    vector_retriever = ChromaVectorRetriever(
        get_embeddings(),
        persist_directory=arguments.persist_directory,
        collection_name=arguments.collection_name,
    )
    bm25_retriever = ChineseBM25Retriever(vector_retriever.load_indexed_chunks())
    retriever = HybridRRFRetriever(
        vector_retriever,
        bm25_retriever,
        per_source_k=arguments.per_source_k,
        rrf_k=arguments.rrf_k,
    )
    results = evaluate_retrieval(retriever, cases, k=arguments.k)
    print(
        "混合检索候选："
        f"向量={arguments.per_source_k} | "
        f"BM25={arguments.per_source_k} | "
        f"RRF k={arguments.rrf_k}"
    )
    print(format_retrieval_evaluation(results, value_label="hybrid_rrf_score"))


if __name__ == "__main__":
    main()
