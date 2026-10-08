"""离线验证 Gradio 界面的会话服务隔离和展示适配。"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from app.application import (
    DocumentIndexingAppConfig,
    LearningAppConfig,
    QuestionAnswerAppConfig,
)
from app.documents import DocumentDeletionResult, DocumentIndexingResult
from app.learning import (
    LearningService,
    LearningSuggestion,
    MemoryConsolidationDraft,
    build_concept_review_items,
)
from app.memory import (
    DocumentPerception,
    EpisodeCitation,
    LearningNote,
    LearningProgress,
    MemoryStore,
    MemoryMaintenanceRecord,
    QuestionAnswerEpisode,
    SavedMemoryConsolidation,
    SemanticConcept,
)
from app.qa.service import AnswerCitation, QuestionAnswerResult
from app.retrieval.retrievers import IndexedDocument
from app.ui.web import (
    MARKDOWN_SPLIT_MODE_CHOICES,
    SessionQuestionAnswerServices,
    archive_learning_episodes,
    ask_in_session,
    analyze_uploaded_markdown,
    build_web_config,
    create_demo,
    delete_indexed_document,
    draft_episode_consolidation_preview,
    get_saved_memory_consolidations,
    export_learning_report,
    get_collection_catalog,
    get_collection_name_choices,
    get_document_perception_display,
    get_concept_review,
    get_learning_center,
    get_episode_archive_overview,
    get_episode_archive_sources,
    preview_learning_memory,
    handle_analyze_markdown,
    handle_ask,
    handle_archive_selected_episodes,
    handle_archive_selection_change,
    handle_refresh_episode_archive,
    handle_restore_archived_episode,
    handle_select_archive_consolidation,
    index_uploaded_markdown,
    save_learning_concept,
    save_learning_consolidation,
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
        self.maintenance_records: list[MemoryMaintenanceRecord] = []
        self.consolidation_draft = MemoryConsolidationDraft("草稿摘要", ())
        self.saved_consolidations: list[SavedMemoryConsolidation] = []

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

    def preview_older_memories(
        self,
        before: datetime,
        record_types: tuple[str, ...] | list[str],
        limit: int = 100,
    ) -> list[MemoryMaintenanceRecord]:
        return [
            item
            for item in self.maintenance_records
            if item.record_type in record_types and item.created_at < before
        ][:limit]

    def draft_episode_consolidation(self, before: datetime, limit: int = 20):
        return self.consolidation_draft

    def save_memory_consolidation(
        self,
        summary: str,
        source_episode_ids: tuple[int, ...] | list[int],
        created_at: datetime | None = None,
    ) -> int:
        if not summary.strip() or not source_episode_ids:
            raise ValueError("总结和来源编号不能为空")
        consolidation_id = len(self.saved_consolidations) + 1
        self.saved_consolidations.insert(
            0,
            SavedMemoryConsolidation(
                consolidation_id,
                summary,
                tuple(source_episode_ids),
                created_at or datetime.now(timezone.utc),
            ),
        )
        return consolidation_id

    def list_recent_memory_consolidations(self, limit: int = 10):
        return self.saved_consolidations[:limit]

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
    test_consolidated_memory_switch()
    test_episode_archive_ui_flow()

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
    learning_service.maintenance_records = [
        MemoryMaintenanceRecord(
            "episode",
            7,
            "旧问题",
            "旧回答",
            datetime(2026, 8, 1, tzinfo=timezone.utc),
        ),
        MemoryMaintenanceRecord(
            "note",
            4,
            "学习笔记",
            "旧笔记内容",
            datetime(2026, 9, 1, tzinfo=timezone.utc),
        ),
    ]
    maintenance_preview = preview_learning_memory(
        "2026-09-10", ["episode", "note"], create_fake_learning_service
    )
    assert "只读预览" in maintenance_preview
    assert "问答 #7" in maintenance_preview
    assert "旧问题" in maintenance_preview
    assert "笔记 #4" in maintenance_preview
    assert "不会归档、删除或修改" in maintenance_preview
    note_only_preview = preview_learning_memory(
        "2026-09-10", ["note"], create_fake_learning_service
    )
    assert "旧笔记内容" in note_only_preview
    assert "旧问题" not in note_only_preview
    assert "没有找到早于截止时间" in preview_learning_memory(
        "2026-07-01", ["episode"], create_fake_learning_service
    )
    learning_service.consolidation_draft = MemoryConsolidationDraft(
        "核心结论：答案应对照检索资料。", (7, 9)
    )
    consolidation_text, consolidation_sources, consolidation_source_ids = draft_episode_consolidation_preview(
        "2026-09-10", create_fake_learning_service
    )
    assert consolidation_text.startswith("核心结论")
    assert "来源问答记录：#7、#9" in consolidation_sources
    assert consolidation_source_ids == [7, 9]
    assert "核心结论：答案应对照检索资料。" in consolidation_text
    assert "尚未保存" in consolidation_sources
    saved_text, save_status = save_learning_consolidation(
        "我检查后的整合结论。",
        consolidation_source_ids,
        create_fake_learning_service,
    )
    assert "我检查后的整合结论。" in saved_text
    assert "来源问答：#7、#9" in saved_text
    assert "原问答仍保留" in save_status
    assert "我检查后的整合结论。" in get_saved_memory_consolidations(
        create_fake_learning_service
    )
    for invalid_cutoff in ("", "not-a-date", "2026-01-01T12:00:00"):
        try:
            preview_learning_memory(
                invalid_cutoff, ["episode"], create_fake_learning_service
            )
        except ValueError:
            pass
        else:
            raise AssertionError("空日期、无效日期或不带时区的时间应被拒绝。")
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


def test_consolidated_memory_switch() -> None:
    """验证开关默认值、页面事件转发和切换时的会话服务隔离。"""
    configs: list[QuestionAnswerAppConfig] = []
    created: list[FakeQuestionAnswerService] = []

    def factory(config: QuestionAnswerAppConfig) -> FakeQuestionAnswerService:
        configs.append(config)
        service = FakeQuestionAnswerService(episode_id=len(created) + 1)
        created.append(service)
        return service

    services = SessionQuestionAnswerServices(factory)
    assert build_web_config("test").use_consolidated_memory is False
    enabled_config = build_web_config("test", use_consolidated_memory=True)
    assert enabled_config.use_consolidated_memory is True
    assert enabled_config.use_semantic_memory is False
    try:
        build_web_config("test", use_consolidated_memory="yes")  # type: ignore[arg-type]
    except TypeError as error:
        assert str(error) == "整合记忆开关必须是布尔值。"
    else:
        raise AssertionError("整合记忆开关应拒绝非布尔值。")

    for index, enabled in enumerate((False, True, True, False)):
        _, _, status = ask_in_session(
            f"问题{index}", "test", "vector", False, "session-switch", services,
            use_consolidated_memory=enabled,
        )
        assert ("已启用整合记忆辅助" in status) is enabled
    assert [config.use_consolidated_memory for config in configs] == [False, True, False]
    assert [service.questions for service in created] == [
        ["问题0"], ["问题1", "问题2"], ["问题3"],
    ]

    # 真实页面事件入口也必须传递新开关，不能仅在配置适配器中生效。
    with patch("app.ui.web._services", services):
        answer, _, status = handle_ask(
            "页面提交", "test", "vector", False, True,
            request=SimpleNamespace(session_hash="callback-session"),  # type: ignore[arg-type]
        )
    assert answer == "回答：页面提交"
    assert configs[-1].use_consolidated_memory is True
    assert "已启用整合记忆辅助" in status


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


def test_episode_archive_ui_flow() -> None:
    """模拟页面归档与恢复：确认、来源校验、会话隔离及清单刷新。"""
    with TemporaryDirectory() as temporary_directory:
        memory_store = MemoryStore(Path(temporary_directory) / "memory.db")
        learning_service = LearningService(memory_store)
        learning_service.initialize()
        old_time = datetime(2026, 9, 1, tzinfo=timezone.utc)
        source_id = memory_store.save_episode(
            QuestionAnswerEpisode("已整合的问题", "原回答", (), old_time)
        )
        other_id = memory_store.save_episode(
            QuestionAnswerEpisode("未整合的问题", "不能归档", (), old_time)
        )
        consolidation_id = learning_service.save_memory_consolidation(
            "我确认过的摘要", (source_id,), old_time
        )

        def learning_factory(config: LearningAppConfig) -> LearningService:
            return learning_service

        consolidation_choices, archived_text, restore_choices = (
            get_episode_archive_overview(learning_factory)
        )
        assert consolidation_choices[0][1] == consolidation_id
        assert "暂无已归档问答" in archived_text
        assert restore_choices == []
        source_preview, source_choices = get_episode_archive_sources(
            consolidation_id, learning_factory
        )
        assert "已整合的问题" in source_preview
        assert [choice[1] for choice in source_choices] == [source_id]

        session_a = FakeQuestionAnswerService(episode_id=1)
        session_b = FakeQuestionAnswerService(episode_id=2)
        qa_services = SessionQuestionAnswerServices(
            lambda config: session_a if config.collection_name == "a" else session_b
        )
        qa_services.get_or_create("session-a", QuestionAnswerAppConfig(collection_name="a"))
        qa_services.get_or_create("session-b", QuestionAnswerAppConfig(collection_name="b"))
        request = SimpleNamespace(session_hash="session-a")
        with patch("app.ui.web.create_learning_service", learning_factory), patch(
            "app.ui.web._services", qa_services
        ):
            refreshed = handle_refresh_episode_archive()
            assert "清单已刷新" in refreshed[6]
            assert refreshed[5].value is False
            selected = handle_select_archive_consolidation(consolidation_id)
            assert "已整合的问题" in selected[0]
            assert selected[2].value is False
            assert handle_archive_selection_change().value is False
            assert "请先选择" in handle_restore_archived_episode(
                None, consolidation_id
            )[6]

            no_confirmation = handle_archive_selected_episodes(
                consolidation_id, [source_id], False, request  # type: ignore[arg-type]
            )
            assert "归档未执行" in no_confirmation[6]
            no_selection = handle_archive_selected_episodes(
                consolidation_id, [], True, request  # type: ignore[arg-type]
            )
            assert "至少选择" in no_selection[6]
            unrelated = handle_archive_selected_episodes(
                consolidation_id, [other_id], True, request  # type: ignore[arg-type]
            )
            assert "归档未执行" in unrelated[6]
            assert learning_service.list_archived_episodes() == []
            assert session_a.clear_count == 0

            archived_result = handle_archive_selected_episodes(
                consolidation_id, [source_id], True, request  # type: ignore[arg-type]
            )
            assert "已归档 1 条问答" in archived_result[6]
            assert "已归档" in archived_result[0]
            assert "未整合的问题" in archived_result[5]
            assert "已整合的问题" not in archived_result[5]
            assert archived_result[7:10] == ("", "", "")
            assert session_a.clear_count == 1
            assert session_b.clear_count == 0
            assert [record.episode_id for record in learning_service.list_archived_episodes()] == [source_id]
            assert get_episode_archive_sources(consolidation_id, learning_factory)[1] == []

            restored_result = handle_restore_archived_episode(source_id, consolidation_id)
            assert "已按原编号恢复" in restored_result[6]
            assert "已整合的问题" in restored_result[5]
            assert learning_service.list_archived_episodes() == []
            assert [choice[1] for choice in get_episode_archive_sources(
                consolidation_id, learning_factory
            )[1]] == [source_id]
            assert session_a.clear_count == 1

    print("页面问答归档与恢复适配测试通过。")


if __name__ == "__main__":
    main()
