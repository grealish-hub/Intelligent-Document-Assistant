"""离线验证 Gradio 界面的会话服务隔离和展示适配。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    QuestionAnswerAppConfig,
)
from app.documents import DocumentDeletionResult
from app.learning import LearningSuggestion
from app.memory import (
    EpisodeCitation,
    LearningNote,
    LearningProgress,
    QuestionAnswerEpisode,
    SemanticConcept,
)
from app.qa.service import AnswerCitation, QuestionAnswerResult
from app.retrieval.retrievers import IndexedDocument
from app.ui.web import (
    SessionQuestionAnswerServices,
    ask_in_session,
    build_web_config,
    create_demo,
    delete_indexed_document,
    export_learning_report,
    get_collection_catalog,
    get_collection_name_choices,
    get_learning_center,
    save_learning_concept,
    save_learning_note,
)


class FakeQuestionAnswerService:
    """记录调用参数的问答服务替身。"""

    def __init__(self, episode_id: int) -> None:
        self.episode_id = episode_id
        self.questions: list[str] = []
        self.clear_count = 0

    def ask(self, question: str) -> QuestionAnswerResult:
        self.questions.append(question)
        return QuestionAnswerResult(
            question=question,
            answer=f"回答：{question}",
            citations=(
                AnswerCitation(
                    source_file="测试文档.md",
                    section_path="测试章节",
                    chunk_index=2,
                ),
            ),
            episode_id=self.episode_id,
        )

    def clear_session(self) -> None:
        self.clear_count += 1


class FakeIndexingService:
    """不连接 Chroma 的文档目录与删除替身。"""

    def __init__(self) -> None:
        self.documents = [
            IndexedDocument("doc-interview", "阿里二面准备.md", 36),
            IndexedDocument("doc-agent", "智能体发展史.md", 39),
        ]

    def list_indexed_documents(self) -> list[IndexedDocument]:
        return list(self.documents)

    def delete_document(self, document_id: str) -> DocumentDeletionResult:
        for document in self.documents:
            if document.document_id == document_id:
                self.documents.remove(document)
                return DocumentDeletionResult(
                    document_id=document_id,
                    chunk_count=document.chunk_count,
                    deleted_upload_paths=(Path("uploads") / document.source_file,),
                    cleanup_warning=None,
                )
        raise ValueError("找不到文档")


class FakeLearningService:
    """不连接 SQLite 的学习中心替身。"""

    def __init__(self) -> None:
        self.notes: list[LearningNote] = []
        self.concepts: list[SemanticConcept] = []
        self.episodes: list[QuestionAnswerEpisode] = []

    def get_progress(self) -> LearningProgress:
        return LearningProgress(2, 3, len(self.notes), len(self.concepts))

    def get_suggestions(self) -> list[LearningSuggestion]:
        return [LearningSuggestion("记录笔记", "需要主动沉淀", "写一条笔记")]

    def list_recent_notes(self, limit: int = 10) -> list[LearningNote]:
        return self.notes[:limit]

    def list_recent_concepts(self, limit: int = 10) -> list[SemanticConcept]:
        return self.concepts[:limit]

    def list_recent_episodes(self, limit: int = 10) -> list[QuestionAnswerEpisode]:
        return self.episodes[:limit]

    def record_note(self, content: str, document_id: str | None = None) -> int:
        self.notes.insert(
            0, LearningNote(content, document_id, datetime.now(timezone.utc))
        )
        return len(self.notes)

    def record_concept(
        self, name: str, summary: str, user_understanding: str
    ) -> int:
        self.concepts.insert(
            0,
            SemanticConcept(
                name, summary, user_understanding, datetime.now(timezone.utc)
            ),
        )
        return len(self.concepts)

    def export_report(self, output_path: Path) -> Path:
        return output_path


def main() -> None:
    """运行不创建浏览器、模型或向量库的界面适配测试。"""
    created_services: list[FakeQuestionAnswerService] = []
    received_configs: list[QuestionAnswerAppConfig] = []

    def create_fake_service(config: QuestionAnswerAppConfig) -> FakeQuestionAnswerService:
        received_configs.append(config)
        service = FakeQuestionAnswerService(episode_id=len(created_services) + 1)
        created_services.append(service)
        return service

    services = SessionQuestionAnswerServices(create_fake_service)
    answer, citations, status = ask_in_session(
        "第一个问题",
        "ali_interview_markdown",
        "vector",
        "session-a",
        services,
    )
    second_answer, _, second_status = ask_in_session(
        "第二个问题",
        "ali_interview_markdown",
        "vector",
        "session-a",
        services,
    )

    assert answer == "回答：第一个问题"
    assert "文件=测试文档.md" not in citations
    assert "`测试文档.md`" in citations
    assert status == "本轮问答已保存为情景记忆，ID=1。"
    assert second_answer == "回答：第二个问题"
    assert second_status == "本轮问答已保存为情景记忆，ID=1。"
    assert len(created_services) == 1
    assert created_services[0].questions == ["第一个问题", "第二个问题"]
    assert received_configs == [
        QuestionAnswerAppConfig(collection_name="ali_interview_markdown")
    ]

    ask_in_session(
        "切换模式问题",
        "ali_interview_markdown",
        "bm25",
        "session-a",
        services,
    )
    assert len(created_services) == 2
    assert received_configs[1] == QuestionAnswerAppConfig(
        collection_name="ali_interview_markdown",
        retriever_mode="bm25",
    )

    ask_in_session(
        "新集合问题",
        "another_collection",
        "bm25",
        "session-a",
        services,
    )
    assert len(created_services) == 3
    assert created_services[2].questions == ["新集合问题"]

    services.clear("session-a")
    assert created_services[2].clear_count == 1
    services.discard("session-a")
    ask_in_session("重新进入", "another_collection", "bm25", "session-a", services)
    assert len(created_services) == 4

    assert build_web_config("  ali_interview_markdown  ").collection_name == (
        "ali_interview_markdown"
    )
    assert build_web_config("ali_interview_markdown", "hybrid").retriever_mode == "hybrid"
    try:
        build_web_config("   ")
    except ValueError as error:
        assert str(error) == "Chroma 集合名不能为空。"
    else:
        raise AssertionError("空白集合名应被拒绝。")
    try:
        build_web_config("ali_interview_markdown", "unsupported")
    except ValueError as error:
        assert str(error) == "检索模式必须是 vector、bm25 或 hybrid。"
    else:
        raise AssertionError("无效检索模式应被拒绝。")
    assert callable(create_demo)

    indexing_service = FakeIndexingService()

    def create_fake_indexing_service(
        config: DocumentIndexingAppConfig,
    ) -> FakeIndexingService:
        assert config.collection_name == "ali_interview_markdown"
        return indexing_service

    catalog, choices = get_collection_catalog(
        "ali_interview_markdown", create_fake_indexing_service
    )
    assert "阿里二面准备.md" in catalog
    assert choices[1][1] == "doc-agent"
    delete_status, catalog_after_delete, choices_after_delete = delete_indexed_document(
        "ali_interview_markdown", "doc-agent", create_fake_indexing_service
    )
    assert "39" in delete_status
    assert "智能体发展史.md" not in catalog_after_delete
    assert choices_after_delete == [("阿里二面准备.md（36 块，doc-interview）", "doc-interview")]
    assert get_collection_name_choices(
        lambda: ["learning_documents", "ali_interview_markdown", "learning_documents"]
    ) == ["ali_interview_markdown", "learning_documents"]

    learning_service = FakeLearningService()

    def create_fake_learning_service(config: LearningAppConfig) -> FakeLearningService:
        assert config == LearningAppConfig()
        return learning_service

    overview, suggestions, records = get_learning_center(create_fake_learning_service)
    assert "已索引文档：2" in overview
    assert "记录笔记" in suggestions
    assert "暂无笔记" in records
    assert "暂无问答历史" in records
    learning_service.episodes = [
        QuestionAnswerEpisode(
            question="最新问题",
            answer="最新回答",
            citations=(EpisodeCitation("测试文档.md", "测试章节", 2),),
            created_at=datetime(2026, 9, 22, 9, 30, tzinfo=timezone.utc),
        ),
        QuestionAnswerEpisode(
            question="较早问题",
            answer="较早回答",
            citations=(),
            created_at=datetime(2026, 9, 22, 8, 30, tzinfo=timezone.utc),
        ),
    ]
    _, _, records = get_learning_center(create_fake_learning_service)
    assert records.index("最新问题") < records.index("较早问题")
    assert "最新回答" in records
    assert "2026-09-22 09:30 UTC" in records
    assert "`测试文档.md` · 测试章节 · 块 2" in records
    assert "**引用**：暂无引用。" in records
    empty_note, overview, _, records = save_learning_note(
        "理解了工作记忆", "doc-interview", create_fake_learning_service
    )
    assert empty_note == ""
    assert "学习笔记：1" in overview
    assert "理解了工作记忆" in records
    assert "最新问题" in records
    concept_result = save_learning_concept(
        "工作记忆", "当前会话的短期上下文", "它不会取代 SQLite", create_fake_learning_service
    )
    assert concept_result[:3] == ("", "", "")
    assert "结构化概念：1" in concept_result[3]
    assert "工作记忆" in concept_result[5]
    assert "最新问题" in concept_result[5]
    report_path = export_learning_report(
        create_fake_learning_service, report_directory="reports"
    )
    assert report_path.parent == Path("reports")
    assert report_path.name.startswith("learning_report_")

    print("Gradio 界面适配离线测试通过。")


if __name__ == "__main__":
    main()
