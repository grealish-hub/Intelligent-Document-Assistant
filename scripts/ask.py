"""调用真实文档问答服务的命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.application import QuestionAnswerAppConfig, create_question_answer_service
from app.qa.service import QuestionAnswerResult


def parse_arguments() -> argparse.Namespace:
    """读取一次真实问答所需的问题和运行配置。"""
    parser = argparse.ArgumentParser(
        description="使用已有 Chroma 文档索引进行一次真实问答。"
    )
    parser.add_argument("question", help="需要向当前文档集合提出的具体问题。")
    parser.add_argument(
        "--persist-directory",
        default="data/chroma",
        help="Chroma 持久化目录，默认为 data/chroma。",
    )
    parser.add_argument(
        "--collection-name",
        default="learning_documents",
        help="要检索的 Chroma 集合名，默认为 learning_documents。",
    )
    parser.add_argument(
        "--memory-db",
        type=Path,
        default=Path("data/memory/learning.db"),
        help="情景记忆 SQLite 文件，默认为 data/memory/learning.db。",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="每次检索的文本块数量，默认为 5。",
    )
    parser.add_argument(
        "--max-context-characters",
        type=int,
        default=6000,
        help="发送给聊天模型的资料字符上限，默认为 6000。",
    )
    parser.add_argument(
        "--retriever-mode",
        choices=("vector", "bm25", "hybrid"),
        default="vector",
        help="问答检索模式，默认 vector；BM25 与 hybrid 会只读加载当前集合的全部文本块。",
    )
    return parser.parse_args()


def build_config(arguments: argparse.Namespace) -> QuestionAnswerAppConfig:
    """将命令行参数转换为应用组装层使用的配置对象。"""
    return QuestionAnswerAppConfig(
        persist_directory=arguments.persist_directory,
        collection_name=arguments.collection_name,
        memory_database_path=arguments.memory_db,
        retrieve_k=arguments.k,
        max_context_characters=arguments.max_context_characters,
        retriever_mode=arguments.retriever_mode,
    )


def print_result(result: QuestionAnswerResult) -> None:
    """以稳定、可读的形式展示一次问答结果。"""
    print(f"问题：{result.question}")
    print(f"\n回答：\n{result.answer}")
    print("\n引用：")
    if not result.citations:
        print("无。")
    else:
        for index, citation in enumerate(result.citations, start=1):
            print(
                f"{index}. 文件={citation.source_file} | "
                f"章节={citation.section_path} | "
                f"块={citation.chunk_index}"
            )

    if result.episode_id is None:
        print("\n情景记忆：未启用。")
    else:
        print(f"\n情景记忆：已保存，ID={result.episode_id}。")


def main() -> None:
    """组装真实服务、执行一次提问并展示回答与引用。"""
    arguments = parse_arguments()
    service = create_question_answer_service(build_config(arguments))
    print_result(service.ask(arguments.question))


if __name__ == "__main__":
    main()
