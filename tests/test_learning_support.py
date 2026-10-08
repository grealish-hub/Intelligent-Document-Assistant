"""离线验证基础学习建议的规则。"""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.learning import (
    LearningService,
    LearningSuggestion,
    build_concept_review_items,
    build_learning_suggestions,
    write_learning_report,
)
from app.memory import (
    EpisodeCitation,
    LearningNote,
    LearningProgress,
    QuestionAnswerEpisode,
    SemanticConcept,
    MemoryStore
)


def main() -> None:
    """验证学习闭环各阶段对应的建议。"""
    assert build_learning_suggestions(LearningProgress(0, 0, 0, 0)) == [
        LearningSuggestion(
            title="先处理一份学习文档",
            reason="当前还没有保存任何文档处理记录。",
            next_action="选择一份 Markdown 或 PDF 文档，完成处理与索引。",
        )
    ]

    assert build_learning_suggestions(LearningProgress(1, 0, 0, 0)) == [
        LearningSuggestion(
            title="围绕文档提出第一个问题",
            reason="已有文档记录，但尚未留下问答学习记录。",
            next_action="从当前文档选择一个概念，提出一个具体的理解问题。",
        )
    ]

    assert build_learning_suggestions(LearningProgress(1, 2, 0, 0)) == [
        LearningSuggestion(
            title="把理解写成学习笔记",
            reason="已经有问答记录，但还没有主动沉淀笔记。",
            next_action="用自己的话记录一条关键结论，并按需要关联文档。",
        ),
        LearningSuggestion(
            title="沉淀一个核心概念",
            reason="已经提过问题，但还没有保存结构化概念记忆。",
            next_action="选择一个已问过的概念，写下总结和自己的理解。",
        ),
    ]

    assert build_learning_suggestions(LearningProgress(1, 2, 3, 4)) == [
        LearningSuggestion(
            title="进行一次复习闭环",
            reason="文档、问答、笔记和概念四类基础学习记录都已具备。",
            next_action="选取一条已有笔记或概念，用自己的话复述后再回到文档核对。",
        )
    ]

    try:
        build_learning_suggestions("错误的进度对象")  # type: ignore[arg-type]
    except TypeError as error:
        assert str(error) == "progress 必须是 LearningProgress。"
    else:
        raise AssertionError("非 LearningProgress 输入应被拒绝。")

    print("基础学习建议测试通过。")
    test_concept_review_items()
    test_learning_report()
    test_learning_service()
    test_memory_consolidation_draft_service()
    test_episode_archive_service_and_report()
    test_document_perception_service()
    test_semantic_concept_service()


def test_concept_review_items() -> None:
    """验证最近概念会按原顺序转换为受限的主动复习清单。"""
    newest_concept = SemanticConcept(
        name="红黑树",
        summary="一种维持近似平衡的二叉搜索树。",
        user_understanding="它能避免长链表造成的查询退化。",
        created_at=datetime(2026, 9, 14, 10, 0, tzinfo=timezone.utc),
    )
    older_concept = SemanticConcept(
        name="哈希冲突",
        summary="不同键可能落入同一个哈希桶。",
        user_understanding="需要通过链表或树等方式处理。",
        created_at=datetime(2026, 9, 14, 9, 0, tzinfo=timezone.utc),
    )

    items = build_concept_review_items([newest_concept, older_concept], limit=1)
    assert [item.name for item in items] == ["红黑树"]
    assert "先不查看对照内容" in items[0].self_test_question
    assert items[0].summary == newest_concept.summary
    assert items[0].user_understanding == newest_concept.user_understanding
    assert build_concept_review_items([]) == []

    try:
        build_concept_review_items([newest_concept], limit=0)
    except ValueError as error:
        assert str(error) == "limit 必须是正整数。"
    else:
        raise AssertionError("非正数 limit 应被拒绝。")

    try:
        build_concept_review_items(["不是概念对象"])  # type: ignore[list-item]
    except TypeError as error:
        assert str(error) == "concepts 中的元素必须是 SemanticConcept。"
    else:
        raise AssertionError("错误的概念元素应被拒绝。")

    print("概念复习规则测试通过。")


def test_learning_report() -> None:
    """验证报告 JSON 的结构、记录截断、中文编码和固定时间。"""
    progress = LearningProgress(1, 2, 3, 4)
    generated_at = datetime(2026, 9, 14, 12, 0, tzinfo=timezone.utc)
    newest_note = LearningNote(
        content="最新笔记",
        document_id="doc_java",
        created_at=datetime(2026, 9, 14, 11, 0, tzinfo=timezone.utc),
    )
    older_note = LearningNote(
        content="较早笔记",
        document_id=None,
        created_at=datetime(2026, 9, 14, 10, 0, tzinfo=timezone.utc),
    )
    episode = QuestionAnswerEpisode(
        question="HashMap 为什么树化？",
        answer="为了避免链表过长时查找退化。",
        citations=(EpisodeCitation("java.md", "数据结构", 1),),
        created_at=datetime(2026, 9, 14, 9, 0, tzinfo=timezone.utc),
    )
    concept = SemanticConcept(
        name="红黑树",
        summary="近似平衡的二叉搜索树。",
        user_understanding="它可以改善长链表情况下的查询效率。",
        created_at=datetime(2026, 9, 14, 8, 0, tzinfo=timezone.utc),
    )

    with TemporaryDirectory() as temporary_directory:
        output_path = Path(temporary_directory) / "reports" / "learning-report.json"
        written_path = write_learning_report(
            output_path,
            progress,
            generated_at,
            recent_notes=[newest_note, older_note],
            recent_episodes=[episode],
            recent_concepts=[concept],
            record_limit=1,
        )

        assert written_path == output_path
        assert output_path.is_file()

        report = json.loads(output_path.read_text(encoding="utf-8"))
        assert report == {
            "report_version": 2,
            "generated_at": "2026-09-14T12:00:00+00:00",
            "progress": {
                "document_count": 1,
                "question_count": 2,
                "note_count": 3,
                "concept_count": 4,
            },
            "suggestions": [
                {
                    "title": "进行一次复习闭环",
                    "reason": "文档、问答、笔记和概念四类基础学习记录都已具备。",
                    "next_action": "选取一条已有笔记或概念，用自己的话复述后再回到文档核对。",
                }
            ],
            "recent_records": {
                "notes": [
                    {
                        "content": "最新笔记",
                        "document_id": "doc_java",
                        "created_at": "2026-09-14T11:00:00+00:00",
                    }
                ],
                "episodes": [
                    {
                        "question": "HashMap 为什么树化？",
                        "answer": "为了避免链表过长时查找退化。",
                        "citations": [
                            {
                                "source_file": "java.md",
                                "section_path": "数据结构",
                                "chunk_index": 1,
                            }
                        ],
                        "created_at": "2026-09-14T09:00:00+00:00",
                    }
                ],
                "concepts": [
                    {
                        "name": "红黑树",
                        "summary": "近似平衡的二叉搜索树。",
                        "user_understanding": "它可以改善长链表情况下的查询效率。",
                        "created_at": "2026-09-14T08:00:00+00:00",
                    }
                ],
            },
        }

    print("学习报告 JSON 导出测试通过。")


def test_learning_service() -> None:
    """验证应用服务可组合笔记、进度、建议和报告导出。"""
    with TemporaryDirectory() as temporary_directory:
        database_path = Path(temporary_directory) / "memory.db"
        memory_store = MemoryStore(database_path)
        service = LearningService(memory_store)
        service.initialize()

        note_id = service.record_note(
            content="先理解概念，再记录自己的解释。",
            document_id="doc_java",
            created_at=datetime(2026, 9, 14, 13, 0, tzinfo=timezone.utc),
        )
        assert note_id == 1
        assert service.list_recent_notes() == [
            LearningNote(
                content="先理解概念，再记录自己的解释。",
                document_id="doc_java",
                created_at=datetime(2026, 9, 14, 13, 0, tzinfo=timezone.utc),
            )
        ]
        episode = QuestionAnswerEpisode(
            question="HashMap 为什么需要树化？",
            answer="为了避免链表过长时查找退化。",
            citations=(EpisodeCitation("java.md", "数据结构", 1),),
            created_at=datetime(2026, 9, 14, 13, 30, tzinfo=timezone.utc),
        )
        memory_store.save_episode(episode)
        assert service.list_recent_episodes() == [episode]
        assert service.get_progress() == LearningProgress(0, 1, 1, 0)
        assert service.get_suggestions()[0].title == "先处理一份学习文档"

        report_path = service.export_report(
            Path(temporary_directory) / "report.json",
            generated_at=datetime(2026, 9, 14, 14, 0, tzinfo=timezone.utc),
            record_limit=1,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["progress"] == {
            "document_count": 0,
            "question_count": 1,
            "note_count": 1,
            "concept_count": 0,
        }
        assert report["recent_records"]["notes"][0]["content"] == (
            "先理解概念，再记录自己的解释。"
        )

    print("学习支持应用服务测试通过。")


def test_memory_consolidation_draft_service() -> None:
    """验证问答整合只生成带来源 ID 的临时草稿，不改动原始学习记录。"""
    cutoff = datetime(2026, 9, 20, tzinfo=timezone.utc)
    with TemporaryDirectory() as temporary_directory:
        memory_store = MemoryStore(Path(temporary_directory) / "memory.db")
        model = FakeListChatModel(responses=["核心结论：先检索资料，再核对引用。"])
        service = LearningService(memory_store, consolidation_model=model)
        service.initialize()
        old_id = memory_store.save_episode(
            QuestionAnswerEpisode(
                "回答应依据什么？",
                "回答以检索资料为依据，并提供引用。",
                (),
                datetime(2026, 9, 1, tzinfo=timezone.utc),
            )
        )
        memory_store.save_episode(
            QuestionAnswerEpisode(
                "较新的问题",
                "较新的回答",
                (),
                datetime(2026, 9, 21, tzinfo=timezone.utc),
            )
        )

        draft = service.draft_episode_consolidation(cutoff)
        assert draft.summary == "核心结论：先检索资料，再核对引用。"
        assert draft.source_record_ids == (old_id,)
        assert service.list_recent_memory_consolidations() == []
        consolidation_id = service.save_memory_consolidation(
            "经我修改并确认的总结。",
            draft.source_record_ids,
            created_at=cutoff,
        )
        saved = service.list_recent_memory_consolidations()
        assert len(saved) == 1
        assert saved[0].consolidation_id == consolidation_id
        assert saved[0].summary == "经我修改并确认的总结。"
        assert saved[0].source_episode_ids == (old_id,)
        assert service.get_progress() == LearningProgress(0, 2, 0, 0)
        assert [episode.question for episode in service.list_recent_episodes()] == [
            "较新的问题",
            "回答应依据什么？",
        ]

        no_model_service = LearningService(MemoryStore(Path(temporary_directory) / "empty.db"))
        no_model_service.initialize()
        empty_draft = no_model_service.draft_episode_consolidation(cutoff)
        assert empty_draft.source_record_ids == ()
        assert "没有问答记录" in empty_draft.summary

        for invalid_limit in (0, 21):
            try:
                service.draft_episode_consolidation(cutoff, invalid_limit)
            except ValueError:
                pass
            else:
                raise AssertionError("整合草稿条数应限定在 1 到 20 条。")

    print("问答记忆整合草稿测试通过。")


def test_episode_archive_service_and_report() -> None:
    """学习服务归档后，近期报告只导出活跃问答，累计进度不变。"""
    old_time = datetime(2026, 9, 1, tzinfo=timezone.utc)
    cutoff = datetime(2026, 9, 10, tzinfo=timezone.utc)
    with TemporaryDirectory() as temporary_directory:
        memory_store = MemoryStore(Path(temporary_directory) / "memory.db")
        service = LearningService(memory_store)
        service.initialize()
        episode = QuestionAnswerEpisode("旧问题", "旧回答", (), old_time)
        episode_id = memory_store.save_episode(episode)
        consolidation_id = service.save_memory_consolidation(
            "用户确认的摘要", (episode_id,), cutoff
        )
        assert service.list_consolidation_source_episodes(consolidation_id)[0].episode_id == episode_id

        service.archive_episodes(consolidation_id, (episode_id,), cutoff)
        assert service.list_recent_episodes() == []
        assert service.list_archived_episodes()[0].episode == episode
        assert service.preview_older_memories(cutoff, ("episode",)) == []
        assert service.get_progress().question_count == 1
        report_path = service.export_report(Path(temporary_directory) / "archived.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["recent_records"]["episodes"] == []
        assert report["progress"]["question_count"] == 1

        service.restore_episode(episode_id)
        assert service.list_recent_episodes() == [episode]
        assert service.list_archived_episodes() == []

    print("学习服务归档与报告读取边界测试通过。")


def test_document_perception_service() -> None:
    """验证已处理文本块可写入感知记忆并影响文档统计。"""
    with TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        source_path = temporary_path / "interview.pdf"
        source_path.write_bytes(b"PDF source")
        markdown_path = temporary_path / "interview.md"
        markdown_path.write_text(
            "## HashMap\n\n| 阈值 | 说明 |\n| --- | --- |\n| 8 | 树化阈值 |\n\n![结构图](tree.png)\n",
            encoding="utf-8",
        )
        metadata = {
            "document_id": "doc_interview",
            "source_file": "interview.pdf",
            "source_path": str(source_path.resolve()),
            "structure_mode": "markdown_headings",
        }
        documents = [
            Document(page_content="第一块", metadata=metadata),
            Document(page_content="第二块", metadata=metadata),
        ]

        service = LearningService(MemoryStore(temporary_path / "memory.db"))
        service.initialize()
        perception = service.record_document_perception(
            documents,
            markdown_path,
            created_at=datetime(2026, 9, 14, 15, 0, tzinfo=timezone.utc),
        )

        assert perception.document_id == "doc_interview"
        assert perception.file_format == "pdf"
        assert perception.file_size_bytes == len(b"PDF source")
        assert perception.table_count == 1
        assert perception.image_count == 1
        assert service.get_document_perception("doc_interview") == perception
        assert service.get_progress() == LearningProgress(1, 0, 0, 0)

    print("文档感知应用服务测试通过。")


def test_semantic_concept_service() -> None:
    """验证概念记录会进入最近列表、进度统计和学习报告。"""
    with TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        service = LearningService(MemoryStore(temporary_path / "memory.db"))
        service.initialize()

        first_id = service.record_concept(
            name="哈希冲突",
            summary="不同键经过哈希计算后可能映射到同一个桶。",
            user_understanding="我理解它是哈希表必须处理的键位置重复情况。",
            created_at=datetime(2026, 9, 14, 16, 0, tzinfo=timezone.utc),
        )
        second_id = service.record_concept(
            name="红黑树",
            summary="一种通过颜色规则维持近似平衡的二叉搜索树。",
            user_understanding="我理解它能避免 HashMap 的长链表查询退化。",
            created_at=datetime(2026, 9, 14, 17, 0, tzinfo=timezone.utc),
        )

        assert first_id == 1
        assert second_id == 2
        assert [concept.name for concept in service.list_recent_concepts()] == [
            "红黑树",
            "哈希冲突",
        ]
        assert [item.name for item in service.get_concept_review_items(limit=1)] == [
            "红黑树"
        ]
        assert service.get_progress() == LearningProgress(0, 0, 0, 2)

        report_path = service.export_report(
            temporary_path / "report.json",
            generated_at=datetime(2026, 9, 14, 18, 0, tzinfo=timezone.utc),
            record_limit=1,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["progress"]["concept_count"] == 2
        assert report["recent_records"]["concepts"] == [
            {
                "name": "红黑树",
                "summary": "一种通过颜色规则维持近似平衡的二叉搜索树。",
                "user_understanding": "我理解它能避免 HashMap 的长链表查询退化。",
                "created_at": "2026-09-14T17:00:00+00:00",
            }
        ]

    print("语义概念应用服务测试通过。")


if __name__ == "__main__":
    main()
