"""以指定检索器生成答案，供人工验收 Top-K 上下文的实际效果。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.qa.evaluation import evaluate_generated_answers, format_answer_evaluation
from app.models import get_chat_model, get_embeddings
from app.retrieval.retrievers import (
    ChromaVectorRetriever,
    ChineseBM25Retriever,
    HybridRRFRetriever,
)
from app.retrieval import load_retrieval_evaluation_cases


def parse_arguments() -> argparse.Namespace:
    """读取回答验收所需的题集、检索模式和上下文长度。"""
    parser = argparse.ArgumentParser(description="评测指定检索模式下的真实问答回答。")
    parser.add_argument("benchmark_path", type=Path, help="人工标注题集 JSON 文件。")
    parser.add_argument("--collection-name", required=True, help="已有 Chroma 集合名。")
    parser.add_argument("--persist-directory", default="data/chroma")
    parser.add_argument(
        "--retriever-mode",
        choices=("bm25", "hybrid"),
        required=True,
        help="本次用于生成回答的检索模式。",
    )
    parser.add_argument("--k", type=int, default=3, help="送入模型的 Top-K 块数。")
    parser.add_argument(
        "--max-context-characters",
        type=int,
        default=6000,
        help="发送给模型的资料字符上限，默认为 6000。",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="额外打印实际发送给模型的完整上下文。",
    )
    return parser.parse_args()


def main() -> None:
    """执行无记忆的真实问答评测；不写入 Chroma 或 SQLite。"""
    arguments = parse_arguments()
    cases = load_retrieval_evaluation_cases(arguments.benchmark_path)
    vector_retriever = ChromaVectorRetriever(
        get_embeddings(),
        persist_directory=arguments.persist_directory,
        collection_name=arguments.collection_name,
    )
    bm25_retriever = ChineseBM25Retriever(vector_retriever.load_indexed_chunks())
    if arguments.retriever_mode == "bm25":
        retriever = bm25_retriever
    else:
        retriever = HybridRRFRetriever(vector_retriever, bm25_retriever)

    results = evaluate_generated_answers(
        retriever,
        get_chat_model(),
        cases,
        retrieve_k=arguments.k,
        max_context_characters=arguments.max_context_characters,
    )
    print(
        "回答验收配置："
        f"模式={arguments.retriever_mode} | Top-K={arguments.k} | "
        f"上下文上限={arguments.max_context_characters}"
    )
    print(format_answer_evaluation(results, show_context=arguments.show_context))


if __name__ == "__main__":
    main()
