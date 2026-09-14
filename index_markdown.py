"""将原生 Markdown 切分、向量化并写入本地 Chroma 的命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys

from app.document_processor import DocumentProcessor
from app.learning_service import LearningService
from app.memory import MemoryStore
from app.models import get_embeddings
from app.rag import DocumentRAG


def parse_arguments() -> argparse.Namespace:
    """读取本次 Markdown 索引和检索验收所需的命令行参数。"""
    parser = argparse.ArgumentParser(
        description="将原生 Markdown 切分、向量化并写入本地 Chroma。"
    )
    parser.add_argument(
        "markdown_path",
        type=Path,
        help="需要索引的本地 UTF-8 Markdown 文件路径。",
    )
    parser.add_argument(
        "--plain-text",
        action="store_true",
        help="不按 Markdown 标题切分，改用纯文本降级策略。",
    )
    parser.add_argument(
        "--query",
        action="append",
        default=[],
        help="索引完成后执行一次检索；可重复传入该参数。",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="每个检索问题返回的文本块数量，默认为 3。",
    )
    parser.add_argument(
        "--persist-directory",
        default="data/chroma",
        help="Chroma 持久化目录，默认为 data/chroma。",
    )
    parser.add_argument(
        "--collection-name",
        default="learning_documents",
        help="Chroma 集合名称，默认为 learning_documents。",
    )
    parser.add_argument(
        "--memory-db",
        type=Path,
        default=Path("data/memory/learning.db"),
        help="学习记忆 SQLite 文件，默认为 data/memory/learning.db。",
    )
    return parser.parse_args()


def main() -> None:
    """执行原生 Markdown 的真实切分、Embedding、索引和可选检索展示。"""
    arguments = parse_arguments()
    if arguments.k < 1:
        raise ValueError("--k 必须大于 0。")

    processor = DocumentProcessor()
    documents = processor.process_markdown_file(
        arguments.markdown_path,
        use_markdown_headings=not arguments.plain_text,
    )
    rag = DocumentRAG(
        get_embeddings(),
        persist_directory=arguments.persist_directory,
        collection_name=arguments.collection_name,
    )
    indexed_count = rag.index_documents(documents)

    document_id = documents[0].metadata["document_id"]
    structure_mode = documents[0].metadata["structure_mode"]
    print(f"文档 ID：{document_id}")
    print(f"切分模式：{structure_mode}")
    print(f"切分块数：{len(documents)}")
    print(f"索引写入数：{indexed_count}")

    # 感知记忆属于学习支持的附加记录，不能掩盖已完成的 Chroma 索引结果。
    try:
        learning_service = LearningService(MemoryStore(arguments.memory_db))
        learning_service.initialize()
        perception = learning_service.record_document_perception(
            documents,
            arguments.markdown_path,
        )
        progress = learning_service.get_progress()
    except (OSError, sqlite3.Error, TypeError, ValueError) as error:
        print(f"警告：索引已完成，但文档感知记忆保存失败：{error}", file=sys.stderr)
    else:
        print(
            "文档感知："
            f"格式={perception.file_format} | "
            f"大小={perception.file_size_bytes} 字节 | "
            f"表格={perception.table_count} | "
            f"图片={perception.image_count}"
        )
        print(
            "学习进度："
            f"文档={progress.document_count} | "
            f"问答={progress.question_count} | "
            f"笔记={progress.note_count} | "
            f"概念={progress.concept_count}"
        )

    for query in arguments.query:
        print(f"\n问题：{query}")
        for rank, (document, distance) in enumerate(
            rag.retrieve_with_scores(query, k=arguments.k),
            start=1,
        ):
            metadata = document.metadata
            preview = document.page_content.replace("\n", " ")[:180]
            print(
                f"Top {rank} | distance={distance:.4f} | "
                f"章节={metadata['section_path']} | "
                f"块={metadata['chunk_index']}"
            )
            print(f"  {preview}")


if __name__ == "__main__":
    main()
