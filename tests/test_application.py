"""离线验证应用组装层的分块配置与检索器模式。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, sentinel

import app.application as application
from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    QuestionAnswerAppConfig,
    create_document_indexing_service,
    create_question_answer_retriever,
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


def test_question_retriever_modes() -> None:
    """验证三种模式只改变检索器组装，不改变问答工作流接口。"""
    config = QuestionAnswerAppConfig(
        persist_directory="data/chroma_controlled",
        collection_name="controlled_chunks",
    )
    vector_retriever = MagicMock()
    vector_retriever.load_indexed_chunks.return_value = [sentinel.document]

    with (
        patch.object(application, "get_embeddings", return_value=sentinel.embeddings),
        patch.object(
            application,
            "ChromaVectorRetriever",
            return_value=vector_retriever,
        ) as vector_retriever_class,
        patch.object(
            application,
            "ChineseBM25Retriever",
            return_value=sentinel.bm25_retriever,
        ) as bm25_retriever_class,
        patch.object(
            application,
            "HybridRRFRetriever",
            return_value=sentinel.hybrid_retriever,
        ) as hybrid_retriever_class,
    ):
        assert create_question_answer_retriever(config) is vector_retriever
        assert (
            create_question_answer_retriever(
                QuestionAnswerAppConfig(
                    persist_directory=config.persist_directory,
                    collection_name=config.collection_name,
                    retriever_mode="bm25",
                )
            )
            is sentinel.bm25_retriever
        )
        assert (
            create_question_answer_retriever(
                QuestionAnswerAppConfig(
                    persist_directory=config.persist_directory,
                    collection_name=config.collection_name,
                    retriever_mode="hybrid",
                )
            )
            is sentinel.hybrid_retriever
        )

    assert vector_retriever_class.call_count == 3
    for call in vector_retriever_class.call_args_list:
        assert call.args == (sentinel.embeddings,)
        assert call.kwargs == {
            "persist_directory": "data/chroma_controlled",
            "collection_name": "controlled_chunks",
        }
    assert bm25_retriever_class.call_count == 2
    bm25_retriever_class.assert_called_with([sentinel.document])
    hybrid_retriever_class.assert_called_once_with(
        vector_retriever,
        sentinel.bm25_retriever,
    )

    try:
        create_question_answer_retriever(
            QuestionAnswerAppConfig(retriever_mode="unsupported")  # type: ignore[arg-type]
        )
    except ValueError as error:
        assert str(error) == "retriever_mode 必须是 vector、bm25 或 hybrid。"
    else:
        raise AssertionError("无效检索模式不应创建成功。")

    print("应用组装层检索模式测试通过。")


def test_consolidated_memory_configuration() -> None:
    """验证概念与整合记忆开关独立，非法预算在初始化依赖前被拒绝。"""
    with (
        patch.object(application, "MemoryStore") as store_class,
        patch.object(application, "create_question_answer_retriever"),
        patch.object(application, "get_chat_model"),
        patch.object(application, "QuestionAnswerService") as service_class,
    ):
        for semantic, consolidated in (
            (False, False), (True, False), (False, True), (True, True)
        ):
            application.create_question_answer_service(
                QuestionAnswerAppConfig(
                    use_semantic_memory=semantic,
                    use_consolidated_memory=consolidated,
                    consolidated_memory_max_records=2,
                    consolidated_memory_max_characters=450,
                )
            )
            kwargs = service_class.call_args.kwargs
            assert kwargs["semantic_memory_store"] is (
                store_class.return_value if semantic else None
            )
            assert kwargs["consolidated_memory_store"] is (
                store_class.return_value if consolidated else None
            )
            assert kwargs["consolidated_memory_max_records"] == 2
            assert kwargs["consolidated_memory_max_characters"] == 450

        store_class.reset_mock()
        for kwargs, expected_error in (
            ({"use_consolidated_memory": "yes"}, TypeError),
            ({"consolidated_memory_max_records": 0}, ValueError),
            ({"consolidated_memory_max_records": True}, ValueError),
            ({"consolidated_memory_max_characters": -1}, ValueError),
        ):
            try:
                application.create_question_answer_service(QuestionAnswerAppConfig(**kwargs))
            except expected_error:
                pass
            else:
                raise AssertionError(f"无效整合记忆配置应被拒绝：{kwargs}")
        store_class.assert_not_called()


if __name__ == "__main__":
    main()
    test_question_retriever_modes()
    test_consolidated_memory_configuration()
