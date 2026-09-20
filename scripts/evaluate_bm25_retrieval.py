"""对已有 Chroma 集合执行只读 BM25 词法检索评测。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.models import get_embeddings
from app.retrieval import (
    evaluate_retrieval,
    format_retrieval_evaluation,
    load_retrieval_evaluation_cases,
)
from app.retrieval.retrievers import ChromaVectorRetriever, ChineseBM25Retriever


def parse_arguments() -> argparse.Namespace:
    """读取 BM25 评测所需的题集、Chroma 集合与 Top-K。"""
    parser = argparse.ArgumentParser(description="评测已有 Chroma 集合的 BM25 词法检索。")
    parser.add_argument(
        "benchmark_path",
        type=Path,
        help="包含人工标注问题和预期章节的 JSON 文件。",
    )
    parser.add_argument(
        "--collection-name",
        required=True,
        help="作为 BM25 语料来源的现有 Chroma 集合名。",
    )
    parser.add_argument(
        "--persist-directory",
        default="data/chroma",
        help="Chroma 持久化目录，默认为 data/chroma。",
    )
    parser.add_argument("--k", type=int, default=3, help="评测 Top-K，默认为 3。")
    return parser.parse_args()


def main() -> None:
    """加载既有文本块后进行纯本地 BM25 评测，不修改 Chroma。"""
    arguments = parse_arguments()
    cases = load_retrieval_evaluation_cases(arguments.benchmark_path)
    vector_retriever = ChromaVectorRetriever(
        get_embeddings(),
        persist_directory=arguments.persist_directory,
        collection_name=arguments.collection_name,
    )
    retriever = ChineseBM25Retriever(vector_retriever.load_indexed_chunks())
    results = evaluate_retrieval(retriever, cases, k=arguments.k)
    print(f"BM25 文本块数：{retriever.document_count}")
    print("BM25 分词：中文单字与相邻双字；英文和数字连续词。")
    print(format_retrieval_evaluation(results, value_label="bm25_score"))


if __name__ == "__main__":
    main()
