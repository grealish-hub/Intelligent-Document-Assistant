"""将原生 Markdown 切分、向量化并写入本地 Chroma 的命令行入口。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.application import (
    DocumentIndexingAppConfig,
    create_document_indexing_service,
)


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
        "--chunk-size",
        type=int,
        default=1000,
        help="单个文本块的最大字符数，默认为 1000。",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="相邻文本块的重叠字符数，默认为 150，且必须小于块大小。",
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

    indexing_service = create_document_indexing_service(
        DocumentIndexingAppConfig(
            persist_directory=arguments.persist_directory,
            collection_name=arguments.collection_name,
            memory_database_path=arguments.memory_db,
            chunk_size=arguments.chunk_size,
            chunk_overlap=arguments.chunk_overlap,
        )
    )
    result = indexing_service.index_markdown(
        arguments.markdown_path,
        split_mode=(
            "plain_text" if arguments.plain_text else "markdown_headings"
        ),
    )

    print(f"文档 ID：{result.document_id}")
    print(f"切分模式：{result.structure_mode}")
    print(f"切分块数：{result.chunk_count}")
    print(f"索引写入数：{result.indexed_count}")

    if result.memory_warning is not None:
        print(f"警告：{result.memory_warning}")
    else:
        assert result.perception is not None
        assert result.progress is not None
        print(
            "文档感知："
            f"格式={result.perception.file_format} | "
            f"大小={result.perception.file_size_bytes} 字节 | "
            f"表格={result.perception.table_count} | "
            f"图片={result.perception.image_count}"
        )
        print(
            "学习进度："
            f"文档={result.progress.document_count} | "
            f"问答={result.progress.question_count} | "
            f"笔记={result.progress.note_count} | "
            f"概念={result.progress.concept_count}"
        )

    for query in arguments.query:
        print(f"\n问题：{query}")
        for rank, (document, distance) in enumerate(
            indexing_service.retrieve_with_scores(query, k=arguments.k),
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
