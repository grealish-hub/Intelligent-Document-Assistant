"""离线验证应用组装层会把分块配置传入文档处理器。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, sentinel

import app.application as application
from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    create_document_indexing_service,
)
from app.documents import MarkdownChunkConfig


def main() -> None:
    """验证索引入口只把指定分块参数传给新建的处理器。"""
    config = DocumentIndexingAppConfig(
        persist_directory="data/chroma_controlled",
        collection_name="controlled_chunks",
        memory_database_path=Path("data/memory/controlled.db"),
        chunk_size=500,
        chunk_overlap=75,
    )

    with (
        patch.object(
            application,
            "create_learning_service",
            return_value=sentinel.learning_service,
        ) as create_learning_service,
        patch.object(application, "get_embeddings", return_value=sentinel.embeddings),
        patch.object(
            application,
            "ChromaVectorRetriever",
            return_value=sentinel.vector_retriever,
        ) as vector_retriever_class,
        patch.object(
            application,
            "DocumentProcessor",
            return_value=sentinel.processor,
        ) as processor_class,
        patch.object(
            application,
            "DocumentIndexingService",
            return_value=sentinel.indexing_service,
        ) as indexing_service_class,
    ):
        service = create_document_indexing_service(config)

    assert service is sentinel.indexing_service
    create_learning_service.assert_called_once_with(
        LearningAppConfig(config.memory_database_path)
    )
    vector_retriever_class.assert_called_once_with(
        sentinel.embeddings,
        persist_directory="data/chroma_controlled",
        collection_name="controlled_chunks",
    )
    processor_class.assert_called_once_with(
        chunk_config=MarkdownChunkConfig(chunk_size=500, chunk_overlap=75)
    )
    indexing_service_class.assert_called_once_with(
        sentinel.processor,
        sentinel.vector_retriever,
        sentinel.learning_service,
    )

    for keyword_arguments, expected_message in (
        ({"chunk_size": 0, "chunk_overlap": 0}, "chunk_size 必须大于 0。"),
        (
            {"chunk_size": 500, "chunk_overlap": 500},
            "chunk_overlap 必须小于 chunk_size。",
        ),
    ):
        try:
            MarkdownChunkConfig(**keyword_arguments)
        except ValueError as error:
            assert str(error) == expected_message
        else:
            raise AssertionError(f"无效配置不应创建成功：{keyword_arguments}")

    print("应用组装层分块配置测试通过。")


if __name__ == "__main__":
    main()
