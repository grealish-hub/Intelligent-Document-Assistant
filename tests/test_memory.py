"""离线验证问答情景记忆的 SQLite 读写。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from app.memory import (
    DocumentPerception,
    EpisodeCitation,
    LearningNote,
    LearningProgress,
    MemoryStore,
    QuestionAnswerEpisode,
    SemanticConcept,
    WorkingMemory,
    WorkingMemoryTurn,
)


def main() -> None:
    """在临时数据库中验证情景记忆的保存和读取。"""
    china_timezone = timezone(timedelta(hours=8))
    first_episode = QuestionAnswerEpisode(
        question="什么是注意力机制？",
        answer="注意力机制会为不同信息分配不同权重。",
        citations=(
            EpisodeCitation(
                source_file="transformer.md",
                section_path="注意力机制",
                chunk_index=3,
            ),
        ),
        created_at=datetime(2026, 9, 11, 10, 0, tzinfo=china_timezone),
    )
    second_episode = QuestionAnswerEpisode(
        question="多头注意力有什么作用？",
        answer="不同注意力头可以学习不同类型的关系。",
        citations=(
            EpisodeCitation(
                source_file="transformer.md",
                section_path="注意力机制 / 多头注意力",
                chunk_index=4,
            ),
            EpisodeCitation(
                source_file="transformer.md",
                section_path="注意力机制 / 输出投影",
                chunk_index=5,
            ),
        ),
        created_at=datetime(2026, 9, 11, 3, 0, tzinfo=timezone.utc),
    )

    with TemporaryDirectory() as temporary_directory:
        database_path = Path(temporary_directory) / "memory.db"
        store = MemoryStore(database_path)
        store.initialize()

        first_id = store.save_episode(first_episode)
        second_id = store.save_episode(second_episode)

        assert first_id == 1
        assert second_id == 2

        latest_episode = store.list_recent_episodes(limit=1)
        assert latest_episode == [second_episode]

        all_episodes = store.list_recent_episodes()
        assert all_episodes == [second_episode, first_episode]
        assert all_episodes[0].citations[1].chunk_index == 5
        assert all_episodes[1].created_at == datetime(
            2026,
            9,
            11,
            2,
            0,
            tzinfo=timezone.utc,
        )

    print("情景记忆 SQLite 读写测试通过。")
    print(f"最近问题：{latest_episode[0].question}")
    print(f"共读取 {len(all_episodes)} 条问答记忆。")

    test_working_memory()
    test_semantic_memory()
    test_document_perception()
    test_learning_notes()
    test_learning_progress()


def test_working_memory() -> None:
    """验证会话工作记忆的状态管理、容量淘汰和清空行为。"""
    citation = EpisodeCitation(
        source_file="transformer.md",
        section_path="注意力机制",
        chunk_index=3,
    )
    first_turn = WorkingMemoryTurn("什么是注意力机制？", "它会分配权重。", (citation,))
    second_turn = WorkingMemoryTurn(
        "什么是多头注意力？", "它学习多种关系。", ()
    )  # 空元组写法是 ()
    third_turn = WorkingMemoryTurn("什么是位置编码？", "它提供位置信息。", ())
    memory = WorkingMemory(max_turns=2)

    memory.set_current_document("transformer-document")
    memory.set_learning_task("理解注意力机制的组成")
    memory.add_turn(first_turn)
    memory.add_turn(second_turn)

    assert memory.current_document_id == "transformer-document"
    assert memory.learning_task == "理解注意力机制的组成"
    assert memory.list_recent_turns() == [second_turn, first_turn]
    assert memory.list_recent_turns(limit=1) == [second_turn]

    memory.add_turn(third_turn)
    assert memory.list_recent_turns() == [third_turn, second_turn]

    memory.clear()
    assert memory.current_document_id is None
    assert memory.learning_task is None
    assert memory.list_recent_turns() == []

    print("会话工作记忆测试通过。")


def test_semantic_memory() -> None:
    """验证语义记忆的写入、排序、读取和必要字段校验。"""
    china_timezone = timezone(timedelta(hours=8))
    first_concept = SemanticConcept(
        name="注意力机制",
        summary="注意力机制会为输入中的不同信息分配不同权重。",
        user_understanding="我理解它是在回答问题时优先关注更相关的信息。",
        created_at=datetime(2026, 9, 11, 10, 0, tzinfo=china_timezone),
    )
    second_concept = SemanticConcept(
        name="多头注意力",
        summary="多个注意力头可并行学习不同类型的关系。",
        user_understanding="我理解每个头像从不同角度阅读同一段文本。",
        created_at=datetime(2026, 9, 11, 3, 0, tzinfo=timezone.utc),
    )

    with TemporaryDirectory() as temporary_directory:
        store = MemoryStore(Path(temporary_directory) / "memory.db")
        store.initialize()

        first_id = store.save_concept(first_concept)
        second_id = store.save_concept(second_concept)
        assert first_id == 1
        assert second_id == 2

        latest_concept = store.list_recent_concepts(limit=1)
        assert latest_concept == [second_concept]

        all_concepts = store.list_recent_concepts()
        assert all_concepts == [second_concept, first_concept]
        assert all_concepts[1].created_at == datetime(
            2026,
            9,
            11,
            2,
            0,
            tzinfo=timezone.utc,
        )

        invalid_concept = SemanticConcept(
            name=" ",
            summary="有效总结",
            user_understanding="有效理解",
            created_at=datetime.now(timezone.utc),
        )
        try:
            store.save_concept(invalid_concept)
        except ValueError as error:
            assert str(error) == "语义记忆中的 name 不能为空。"
        else:
            raise AssertionError("空白概念名称应被拒绝。")

    print("语义记忆 SQLite 读写测试通过。")


def test_document_perception() -> None:
    """验证感知记忆的写入、覆盖更新、读取和必要字段校验。"""
    first_perception = DocumentPerception(
        document_id="doc_transformer",
        source_file="transformer.pdf",
        file_format="pdf",
        file_size_bytes=1024,
        structure_mode="plain_text",
        table_count=0,
        image_count=0,
        created_at=datetime(2026, 9, 11, 2, 0, tzinfo=timezone.utc),
    )
    updated_perception = DocumentPerception(
        document_id="doc_transformer",
        source_file="transformer.pdf",
        file_format="pdf",
        file_size_bytes=1024,
        structure_mode="markdown_headings",
        table_count=3,
        image_count=2,
        created_at=datetime(2026, 9, 11, 3, 0, tzinfo=timezone.utc),
    )

    with TemporaryDirectory() as temporary_directory:
        store = MemoryStore(Path(temporary_directory) / "memory.db")
        store.initialize()

        assert store.get_document_perception("doc_transformer") is None
        store.save_document_perception(first_perception)
        assert store.get_document_perception("doc_transformer") == first_perception

        store.save_document_perception(updated_perception)
        assert store.get_document_perception("doc_transformer") == updated_perception

        invalid_perception = DocumentPerception(
            document_id="doc_invalid",
            source_file="invalid.pdf",
            file_format="pdf",
            file_size_bytes=-1,
            structure_mode="plain_text",
            table_count=0,
            image_count=0,
            created_at=datetime.now(timezone.utc),
        )
        try:
            store.save_document_perception(invalid_perception)
        except ValueError as error:
            assert str(error) == "感知记忆中的 file_size_bytes 必须是非负整数。"
        else:
            raise AssertionError("负数文件大小应被拒绝。")

    print("感知记忆 SQLite 读写测试通过。")


def test_learning_notes() -> None:
    """验证笔记写入、可选文档关联、筛选、排序和必要字段校验。"""
    first_note = LearningNote(
        content="HashMap 的树化阈值需要结合容量条件一起记忆。",
        document_id="doc_java_interview",
        created_at=datetime(2026, 9, 13, 9, 0, tzinfo=timezone.utc),
    )
    general_note = LearningNote(
        content="复习时先用自己的话解释，再回到原文核对。",
        document_id=None,
        created_at=datetime(2026, 9, 13, 10, 0, tzinfo=timezone.utc),
    )
    second_document_note = LearningNote(
        content="数据库索引需要从查询速度和写入成本两面理解。",
        document_id="doc_java_interview",
        created_at=datetime(2026, 9, 13, 11, 0, tzinfo=timezone.utc),
    )

    with TemporaryDirectory() as temporary_directory:
        store = MemoryStore(Path(temporary_directory) / "memory.db")
        store.initialize()

        assert store.save_note(first_note) == 1
        assert store.save_note(general_note) == 2
        assert store.save_note(second_document_note) == 3

        assert store.list_recent_notes(limit=2) == [
            second_document_note,
            general_note,
        ]
        assert store.list_recent_notes(document_id="doc_java_interview") == [
            second_document_note,
            first_note,
        ]
        assert store.list_recent_notes(document_id="doc_missing") == []

        invalid_note = LearningNote(
            content=" ",
            document_id=None,
            created_at=datetime.now(timezone.utc),
        )
        try:
            store.save_note(invalid_note)
        except ValueError as error:
            assert str(error) == "学习笔记中的 content 不能为空。"
        else:
            raise AssertionError("空白笔记内容应被拒绝。")

    print("学习笔记 SQLite 读写测试通过。")


def test_learning_progress() -> None:
    """验证空数据库和混合学习记录的只读进度统计。"""
    citation = EpisodeCitation(
        source_file="java.md",
        section_path="数据结构",
        chunk_index=1,
    )
    episode = QuestionAnswerEpisode(
        question="HashMap 为什么需要树化？",
        answer="为降低长链表情况下的查找复杂度。",
        citations=(citation,),
        created_at=datetime(2026, 9, 13, 9, 0, tzinfo=timezone.utc),
    )
    concept = SemanticConcept(
        name="红黑树",
        summary="一种保持近似平衡的二叉搜索树。",
        user_understanding="它用于避免哈希冲突链过长时查询退化。",
        created_at=datetime(2026, 9, 13, 9, 10, tzinfo=timezone.utc),
    )
    perception = DocumentPerception(
        document_id="doc_java_interview",
        source_file="阿里二面准备.md",
        file_format="markdown",
        file_size_bytes=1024,
        structure_mode="markdown_headings",
        table_count=0,
        image_count=0,
        created_at=datetime(2026, 9, 13, 9, 20, tzinfo=timezone.utc),
    )
    document_note = LearningNote(
        content="树化阈值还要结合数组容量条件理解。",
        document_id="doc_java_interview",
        created_at=datetime(2026, 9, 13, 9, 30, tzinfo=timezone.utc),
    )
    general_note = LearningNote(
        content="复习完一个概念后，用自己的话复述它。",
        document_id=None,
        created_at=datetime(2026, 9, 13, 9, 40, tzinfo=timezone.utc),
    )

    with TemporaryDirectory() as temporary_directory:
        store = MemoryStore(Path(temporary_directory) / "memory.db")
        store.initialize()

        assert store.get_learning_progress() == LearningProgress(0, 0, 0, 0)

        store.save_episode(episode)
        store.save_concept(concept)
        store.save_document_perception(perception)
        store.save_note(document_note)
        store.save_note(general_note)

        assert store.get_learning_progress() == LearningProgress(1, 1, 2, 1)

    print("学习进度统计测试通过。")


if __name__ == "__main__":
    main()
