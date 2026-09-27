"""离线验证 Gradio 界面的会话服务隔离和展示适配。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    QuestionAnswerAppConfig,
)
from app.documents import DocumentDeletionResult, DocumentIndexingResult
from app.learning import LearningSuggestion, build_concept_review_items
from app.memory import (
    DocumentPerception,
    EpisodeCitation,
    LearningNote,
    LearningProgress,
    QuestionAnswerEpisode,
    SemanticConcept,
)
from app.qa.service import AnswerCitation, QuestionAnswerResult
from app.retrieval.retrievers import IndexedDocument
from app.ui.web import (
    MARKDOWN_SPLIT_MODE_CHOICES,
    SessionQuestionAnswerServices,
    ask_in_session,
    analyze_uploaded_markdown,
    build_web_config,
    create_demo,
    delete_indexed_document,
    export_learning_report,
    get_collection_catalog,
    get_collection_name_choices,
    get_document_perception_display,
    get_concept_review,
    get_learning_center,
    handle_analyze_markdown,
    index_uploaded_markdown,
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
        self.last_split_mode: str | None = None

    def index_uploaded_markdown(
        self,
        uploaded_path: str,
        *,
        split_mode: str = "markdown_headings",
    ) -> DocumentIndexingResult:
        self.last_split_mode = split_mode
        return DocumentIndexingResult(
            document_id="doc-uploaded",
            source_file=Path(uploaded_path).name,
            stored_path=Path(uploaded_path),
            structure_mode=split_mode,
            chunk_count=2,
            indexed_count=2,
            perception=None,
            progress=None,
            memory_warning=None,
        )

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
        self.perceptions: dict[str, DocumentPerception] = {}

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

    def get_document_perception(
        self, document_id: str
    ) -> DocumentPerception | None:
        return self.perceptions.get(document_id)

    def get_concept_review_items(self, limit: int = 3):
        return build_concept_review_items(self.concepts, limit)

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
    test_markdown_analysis_adapter()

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
        False,
        "session-a",
        services,
    )
    second_answer, _, second_status = ask_in_session(
        "第二个问题",
        "ali_interview_markdown",
        "vector",
        False,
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
        False,
        "session-a",
        services,
    )
    assert len(created_services) == 2
    assert received_configs[1] == QuestionAnswerAppConfig(
        collection_name="ali_interview_markdown",
        retriever_mode="bm25",
    )

    _, _, semantic_status = ask_in_session(
        "启用语义记忆",
        "ali_interview_markdown",
        "bm25",
        True,
        "session-a",
        services,
    )
    assert len(created_services) == 3
    assert received_configs[2] == QuestionAnswerAppConfig(
        collection_name="ali_interview_markdown",
        retriever_mode="bm25",
        use_semantic_memory=True,
    )
    assert "已启用概念记忆辅助" in semantic_status

    ask_in_session(
        "新集合问题",
        "another_collection",
        "bm25",
        True,
        "session-a",
        services,
    )
    assert len(created_services) == 4
    assert created_services[3].questions == ["新集合问题"]

    services.clear("session-a")
    assert created_services[3].clear_count == 1
    services.discard("session-a")
    ask_in_session(
        "重新进入",
        "another_collection",
        "bm25",
        True,
        "session-a",
        services,
    )
    assert len(created_services) == 5

    assert build_web_config("  ali_interview_markdown  ").collection_name == (
        "ali_interview_markdown"
    )
    assert build_web_config("ali_interview_markdown", "hybrid").retriever_mode == "hybrid"
    assert build_web_config(
        "ali_interview_markdown", "hybrid", True
    ).use_semantic_memory is True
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
    try:
        build_web_config("ali_interview_markdown", "vector", "yes")  # type: ignore[arg-type]
    except TypeError as error:
        assert str(error) == "语义记忆开关必须是布尔值。"
    else:
        raise AssertionError("非布尔语义记忆开关应被拒绝。")
    demo = create_demo()
    assert demo is not None

    indexing_service = FakeIndexingService()

    def create_fake_indexing_service(
        config: DocumentIndexingAppConfig,
    ) -> FakeIndexingService:
        assert config.collection_name == "ali_interview_markdown"
        return indexing_service

    with TemporaryDirectory() as temporary_directory:
        upload_path = Path(temporary_directory) / "user-choice.md"
        upload_path.write_text("测试文档", encoding="utf-8")
        collection, index_status = index_uploaded_markdown(
            str(upload_path),
            "ali_interview_markdown",
            create_fake_indexing_service,
            "plain_text",
        )
        assert collection == "ali_interview_markdown"
        assert indexing_service.last_split_mode == "plain_text"
        assert "plain_text" in index_status

        index_uploaded_markdown(
            str(upload_path),
            "ali_interview_markdown",
            create_fake_indexing_service,
        )
        assert indexing_service.last_split_mode == "markdown_headings"

        try:
            index_uploaded_markdown(
                str(upload_path),
                "ali_interview_markdown",
                create_fake_indexing_service,
                "unsupported",
            )
        except ValueError as error:
            assert str(error) == (
                "切分模式必须是 markdown_headings 或 plain_text。"
            )
        else:
            raise AssertionError("界面适配器应拒绝不支持的切分模式。")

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

    learning_service.perceptions = {
        "doc-interview": DocumentPerception(
            document_id="doc-interview",
            source_file="阿里二面准备.md",
            file_format="md",
            file_size_bytes=2048,
            structure_mode="markdown_headings",
            table_count=1,
            image_count=0,
            created_at=datetime(2026, 9, 23, 8, 0, tzinfo=timezone.utc),
        ),
        "doc-plain": DocumentPerception(
            document_id="doc-plain",
            source_file="转换结果.md",
            file_format="md",
            file_size_bytes=1024,
            structure_mode="plain_text",
            table_count=0,
            image_count=2,
            created_at=datetime(2026, 9, 23, 8, 0, tzinfo=timezone.utc),
        ),
    }
    headings_perception = get_document_perception_display(
        "doc-interview", create_fake_learning_service
    )
    assert "阿里二面准备.md" in headings_perception
    assert "表格 1 个 · 图片 0 个" in headings_perception
    assert "可信的 Markdown 标题切分" in headings_perception
    plain_text_perception = get_document_perception_display(
        "doc-plain", create_fake_learning_service
    )
    assert "未依赖标题切分" in plain_text_perception
    assert "无标题正文" in plain_text_perception
    assert "尚未找到该文档的感知记录" in get_document_perception_display(
        "missing-document", create_fake_learning_service
    )
    assert "暂无已保存的概念" in get_concept_review(create_fake_learning_service)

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
    concept_review = get_concept_review(create_fake_learning_service)
    assert "工作记忆" in concept_review
    assert "自测问题" in concept_review
    assert "当前会话的短期上下文" in concept_review
    report_path = export_learning_report(
        create_fake_learning_service, report_directory="reports"
    )
    assert report_path.parent == Path("reports")
    assert report_path.name.startswith("learning_report_")

    print("Gradio 界面适配离线测试通过。")


def test_markdown_analysis_adapter() -> None:
    """验证上传 Markdown 到分析展示值和建议选择值的界面适配。"""
    try:
        analyze_uploaded_markdown(None)
    except ValueError as error:
        assert str(error) == "请先上传一个 Markdown 文件，再进行结构分析。"
    else:
        raise AssertionError("未上传文件时应提示用户先上传 Markdown。")

    with TemporaryDirectory() as temporary_directory:
        markdown_path = Path(temporary_directory) / "structured.md"
        markdown_path.write_text(
            "# 概览\n\n概览正文。\n\n## 细节\n\n细节正文。",
            encoding="utf-8",
        )
        analysis_text, recommended_mode = analyze_uploaded_markdown(
            str(markdown_path)
        )

        assert "有效标题：2 个（H1、H2）" in analysis_text
        assert "含正文的标题章节：2 个" in analysis_text
        assert "按 Markdown 标题切分" in analysis_text
        assert recommended_mode == "markdown_headings"
        _, recommended_radio = handle_analyze_markdown(str(markdown_path))
        assert recommended_radio.value == "markdown_headings"

        plain_path = Path(temporary_directory) / "plain.md"
        plain_path.write_text("没有标题的普通正文。", encoding="utf-8")
        plain_text, plain_mode = analyze_uploaded_markdown(str(plain_path))
        assert "未检测到" in plain_text
        assert plain_mode == "plain_text"

        empty_path = Path(temporary_directory) / "empty.md"
        empty_path.write_text("  \n", encoding="utf-8")
        empty_text, empty_mode = analyze_uploaded_markdown(str(empty_path))
        assert "内容为空" in empty_text
        assert empty_mode == "plain_text"

        unsupported_path = Path(temporary_directory) / "document.pdf"
        unsupported_path.write_bytes(b"not parsed in this stage")
        try:
            analyze_uploaded_markdown(str(unsupported_path))
        except ValueError as error:
            assert str(error) == "仅支持 Markdown 文件，当前文件为：document.pdf"
        else:
            raise AssertionError("当前阶段应拒绝非 Markdown 文件的结构分析。")

        missing_path = Path(temporary_directory) / "missing.md"
        try:
            analyze_uploaded_markdown(str(missing_path))
        except FileNotFoundError as error:
            assert "找不到 Markdown 文件" in str(error)
        else:
            raise AssertionError("不存在的 Markdown 文件应被拒绝。")

    assert dict((mode, label) for label, mode in MARKDOWN_SPLIT_MODE_CHOICES) == {
        "markdown_headings": "按 Markdown 标题切分",
        "plain_text": "按纯文本切分",
    }


if __name__ == "__main__":
    main()
