"""结构化记忆的 SQLite 持久化仓库。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.memory.models import (
    DocumentPerception,
    EpisodeCitation,
    LearningNote,
    LearningProgress,
    QuestionAnswerEpisode,
    SemanticConcept,
)


class MemoryStore:
    """使用 SQLite 保存结构化记忆数据。"""

    def __init__(self, database_path: str | Path) -> None:
        """记录 SQLite 数据库文件的位置。

        Args:
            database_path: SQLite 数据库文件路径。
        """
        self.database_path = Path(database_path)

    def _connect(self) -> sqlite3.Connection:
        """创建一个已配置的 SQLite 连接。

        Returns:
            sqlite3.Connection: 已启用外键约束和行对象访问的数据库连接。

        Raises:
            sqlite3.Error: SQLite 无法打开数据库或设置连接时抛出。
        """
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row # 查询结果变为类字典对象，可以用列名访问:row["name"] ,可读性更高
        connection.execute("PRAGMA foreign_keys = ON") # 显式启用外键检查，确保引用完整性
        return connection

    def initialize(self) -> None:
        """创建数据库目录以及已支持的记忆数据表。

        Raises:
            OSError: 无法创建数据库父目录时抛出。
            sqlite3.Error: 无法创建数据库或数据表时抛出。
        """
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        connection = self._connect()
        try:
            with connection:

                # 问答情景记忆
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS question_answer_episodes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        question TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        citations_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """)

                # 语义记忆
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS semantic_concepts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        user_understanding TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """)

                # 文档感知记忆, document_id 为主键, 是为了保证一份稳定文档只保留一条当前感知结果
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS document_perceptions (
                        document_id TEXT PRIMARY KEY,
                        source_file TEXT NOT NULL,
                        file_format TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL,
                        structure_mode TEXT NOT NULL,
                        table_count INTEGER NOT NULL,
                        image_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """)

                # 学习笔记。document_id 可为空，使通用笔记和文档关联笔记共用一张表。
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS learning_notes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        content TEXT NOT NULL,
                        document_id TEXT,
                        created_at TEXT NOT NULL
                    )
                    """)
        finally:
            connection.close()

    def save_episode(self, episode: QuestionAnswerEpisode) -> int:
        """保存一条问答情景记忆并返回数据库编号。

        Args:
            episode: 需要持久化的问答情景记忆。

        Returns:
            int: SQLite 为该记录生成的自增主键。

        Raises:
            ValueError: 问题、回答或引用字段无效，或者发生时间没有时区时抛出。
            sqlite3.Error: 无法写入数据库时抛出。
        """
        if not isinstance(episode.question, str) or not episode.question.strip():
            raise ValueError("情景记忆中的 question 不能为空。")
        if not isinstance(episode.answer, str) or not episode.answer.strip():
            raise ValueError("情景记忆中的 answer 不能为空。")
        if episode.created_at.tzinfo is None or episode.created_at.utcoffset() is None:
            raise ValueError("情景记忆中的 created_at 必须包含时区。")

        citation_values: list[dict[str, str | int]] = []
        for citation in episode.citations:
            if not citation.source_file.strip():
                raise ValueError("情景记忆引用中的 source_file 不能为空。")
            if not citation.section_path.strip():
                raise ValueError("情景记忆引用中的 section_path 不能为空。")
            if type(citation.chunk_index) is not int or citation.chunk_index < 0:
                raise ValueError("情景记忆引用中的 chunk_index 必须是非负整数。")

            # SQLite不能直接保存 Python 的元组和 dataclass，所以先转换为普通字典列表
            citation_values.append(
                {
                    "source_file": citation.source_file,
                    "section_path": citation.section_path,
                    "chunk_index": citation.chunk_index,
                }
            )

        # 然后序列化后保存,ensure_ascii=False 用于支持中文等非 ASCII 字符的 JSON 字符串表示
        citations_json = json.dumps(citation_values, ensure_ascii=False)
        # 将时间转换为UTC时间,然后转换为 ISO 8601 格式
        created_at = episode.created_at.astimezone(timezone.utc).isoformat()

        episode_id: int | None = None
        connection = self._connect()
        try:
            with connection:

                # 参数化查询，防止 SQL 注入
                cursor = connection.execute(
                    """
                    INSERT INTO question_answer_episodes (
                        question,
                        answer,
                        citations_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        episode.question,
                        episode.answer,
                        citations_json,
                        created_at,
                    ),
                )
                episode_id = cursor.lastrowid
        finally:
            connection.close()

        if episode_id is None:
            raise sqlite3.DatabaseError("SQLite 没有返回情景记忆的主键。")

        return episode_id

    def list_recent_episodes(self, limit: int = 20) -> list[QuestionAnswerEpisode]:
        """按发生时间从新到旧读取问答情景记忆。

        Args:
            limit: 最多返回的情景记忆数量。

        Returns:
            list[QuestionAnswerEpisode]: 已从数据库字段还原的问答情景记忆。

        Raises:
            ValueError: `limit` 不是正整数，或数据库中的引用 JSON 无效时抛出。
            sqlite3.Error: 无法读取数据库时抛出。
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("limit 必须是正整数。")

        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT question, answer, citations_json, created_at
                FROM question_answer_episodes
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            connection.close()

        episodes: list[QuestionAnswerEpisode] = []

        # 从数据库中读取的 JSON 字符串需要反序列化为 Python 字典列表
        for row in rows:
            citation_values = json.loads(row["citations_json"])
            if not isinstance(citation_values, list):
                raise ValueError("数据库中的 citations_json 必须是 JSON 数组。")

            citations = tuple(
                EpisodeCitation(
                    source_file=citation["source_file"],
                    section_path=citation["section_path"],
                    chunk_index=citation["chunk_index"],
                )
                for citation in citation_values
            )
            episodes.append(
                QuestionAnswerEpisode(
                    question=row["question"],
                    answer=row["answer"],
                    citations=citations,
                    created_at=datetime.fromisoformat(
                        row["created_at"]
                    ),  # 恢复为带时区的 datetime
                )
            )

        return episodes

    def save_concept(self, concept: SemanticConcept) -> int:
        """保存一条语义记忆并返回数据库编号。

        Args:
            concept: 需要持久化的学习概念。

        Returns:
            int: SQLite 为该记录生成的自增主键。

        Raises:
            ValueError: 概念字段无效，或者创建时间没有时区时抛出。
            sqlite3.Error: 无法写入数据库时抛出。
        """
        for field_name, field_value in (
            ("name", concept.name),
            ("summary", concept.summary),
            ("user_understanding", concept.user_understanding),
        ):
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(f"语义记忆中的 {field_name} 不能为空。")
        if concept.created_at.tzinfo is None or concept.created_at.utcoffset() is None:
            raise ValueError("语义记忆中的 created_at 必须包含时区。")

        concept_id: int | None = None
        connection = self._connect()
        try:
            with connection:
                # 依旧是参数化查询，防止 SQL 注入
                cursor = connection.execute(
                    """
                    INSERT INTO semantic_concepts (
                        name,
                        summary,
                        user_understanding,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        concept.name,
                        concept.summary,
                        concept.user_understanding,
                        concept.created_at.astimezone(timezone.utc).isoformat(),
                    ),
                )
                concept_id = cursor.lastrowid
        finally:
            connection.close()

        if concept_id is None:
            raise sqlite3.DatabaseError("SQLite 没有返回语义记忆的主键。")

        return concept_id

    def list_recent_concepts(self, limit: int = 20) -> list[SemanticConcept]:
        """按创建时间从新到旧读取语义记忆。

        Args:
            limit: 最多返回的概念数量。

        Returns:
            list[SemanticConcept]: 已从数据库字段还原的学习概念。

        Raises:
            ValueError: `limit` 不是正整数时抛出。
            sqlite3.Error: 无法读取数据库时抛出。
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("limit 必须是正整数。")

        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT name, summary, user_understanding, created_at
                FROM semantic_concepts
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            connection.close()

        return [
            SemanticConcept(
                name=row["name"],
                summary=row["summary"],
                user_understanding=row["user_understanding"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def save_document_perception(self, perception: DocumentPerception) -> None:
        """保存一份文档感知结果；相同文档 ID 的记录会被最新结果覆盖。

        Args:
            perception: 需要持久化的文档处理特征。

        Raises:
            ValueError: 文本字段、数量字段或创建时间无效时抛出。
            sqlite3.Error: 无法写入数据库时抛出。
        """

        # 字段校验
        for field_name, field_value in (
            ("document_id", perception.document_id),
            ("source_file", perception.source_file),
            ("file_format", perception.file_format),
            ("structure_mode", perception.structure_mode),
        ):
            if not isinstance(field_value, str) or not field_value.strip():
                raise ValueError(f"感知记忆中的 {field_name} 不能为空。")
        for field_name, field_value in (
            ("file_size_bytes", perception.file_size_bytes),
            ("table_count", perception.table_count),
            ("image_count", perception.image_count),
        ):
            if type(field_value) is not int or field_value < 0:
                raise ValueError(f"感知记忆中的 {field_name} 必须是非负整数。")
        if (
            perception.created_at.tzinfo is None
            or perception.created_at.utcoffset() is None
        ):
            raise ValueError("感知记忆中的 created_at 必须包含时区。")

        connection = self._connect()
        try:
            with connection:

                # 首次处理某文档时会插入记录；如果同一个 document_id 再次保存，则更新已有记录。
                connection.execute(
                    """
                    INSERT INTO document_perceptions (
                        document_id,
                        source_file,
                        file_format,
                        file_size_bytes,
                        structure_mode,
                        table_count,
                        image_count,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(document_id) DO UPDATE SET
                        source_file = excluded.source_file,
                        file_format = excluded.file_format,
                        file_size_bytes = excluded.file_size_bytes,
                        structure_mode = excluded.structure_mode,
                        table_count = excluded.table_count,
                        image_count = excluded.image_count,
                        created_at = excluded.created_at
                    """,
                    (
                        perception.document_id,
                        perception.source_file,
                        perception.file_format,
                        perception.file_size_bytes,
                        perception.structure_mode,
                        perception.table_count,
                        perception.image_count,
                        perception.created_at.astimezone(timezone.utc).isoformat(),
                    ),
                )
        finally:
            connection.close()

    def get_document_perception(
        self,
        document_id: str,
    ) -> DocumentPerception | None:
        """根据文档 ID 读取最新的感知记忆。

        Args:
            document_id: 需要查询的稳定文档标识。

        Returns:
            DocumentPerception | None: 找到时返回文档特征，否则返回 `None`。

        Raises:
            ValueError: `document_id` 不是非空字符串时抛出。
            sqlite3.Error: 无法读取数据库时抛出。
        """
        
        # 字段校验
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id 必须是非空字符串。")

        connection = self._connect()
        try:
            #执行查询
            row = connection.execute(
                """
                SELECT
                    document_id,
                    source_file,
                    file_format,
                    file_size_bytes,
                    structure_mode,
                    table_count,
                    image_count,
                    created_at
                FROM document_perceptions
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()
        finally:
            connection.close()

        if row is None:
            return None

        return DocumentPerception(
            document_id=row["document_id"],
            source_file=row["source_file"],
            file_format=row["file_format"],
            file_size_bytes=row["file_size_bytes"],
            structure_mode=row["structure_mode"],
            table_count=row["table_count"],
            image_count=row["image_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def save_note(self, note: LearningNote) -> int:
        """保存一条学习笔记并返回数据库编号。

        Args:
            note: 需要持久化的用户学习笔记。

        Returns:
            int: SQLite 为该记录生成的自增主键。

        Raises:
            ValueError: 笔记内容、文档 ID 或创建时间无效时抛出。
            sqlite3.Error: 无法写入数据库时抛出。
        """
        if not isinstance(note.content, str) or not note.content.strip():
            raise ValueError("学习笔记中的 content 不能为空。")
        if note.document_id is not None and (
            not isinstance(note.document_id, str) or not note.document_id.strip()
        ):
            raise ValueError("学习笔记中的 document_id 必须是非空字符串或 None。")
        if note.created_at.tzinfo is None or note.created_at.utcoffset() is None:
            raise ValueError("学习笔记中的 created_at 必须包含时区。")

        note_id: int | None = None
        connection = self._connect()
        try:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO learning_notes (content, document_id, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (
                        note.content,
                        note.document_id,
                        note.created_at.astimezone(timezone.utc).isoformat(),
                    ),
                )
                note_id = cursor.lastrowid
        finally:
            connection.close()

        if note_id is None:
            raise sqlite3.DatabaseError("SQLite 没有返回学习笔记的主键。")

        return note_id

    def list_recent_notes(
        self,
        limit: int = 20,
        document_id: str | None = None,
    ) -> list[LearningNote]:
        """按创建时间从新到旧读取学习笔记，可选地限定到一份文档。

        Args:
            limit: 最多返回的笔记数量。
            document_id: 需要筛选的稳定文档标识；省略时读取所有笔记。

        Returns:
            list[LearningNote]: 已从数据库字段还原的学习笔记。

        Raises:
            ValueError: `limit` 或 `document_id` 无效时抛出。
            sqlite3.Error: 无法读取数据库时抛出。
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("limit 必须是正整数。")
        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id 必须是非空字符串或 None。")

        connection = self._connect()
        try:
            if document_id is None:
                rows = connection.execute(
                    """
                    SELECT content, document_id, created_at
                    FROM learning_notes
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT content, document_id, created_at
                    FROM learning_notes
                    WHERE document_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (document_id, limit),
                ).fetchall()
        finally:
            connection.close()

        return [
            LearningNote(
                content=row["content"],
                document_id=row["document_id"],
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def get_learning_progress(self) -> LearningProgress:
        """汇总当前数据库中的基础学习进度。

        文档数量来自 ``document_perceptions``，因此只统计已保存文档
        感知结果的稳定文档；本方法不推断学习时长或掌握程度。

        Returns:
            LearningProgress: 四类已持久化记录的当前数量快照。

        Raises:
            sqlite3.Error: 无法读取数据库时抛出。
        """
        connection = self._connect()
        try:
            document_count = connection.execute(
                "SELECT COUNT(*) FROM document_perceptions"
            ).fetchone()[0]
            question_count = connection.execute(
                "SELECT COUNT(*) FROM question_answer_episodes"
            ).fetchone()[0]
            note_count = connection.execute(
                "SELECT COUNT(*) FROM learning_notes"
            ).fetchone()[0]
            concept_count = connection.execute(
                "SELECT COUNT(*) FROM semantic_concepts"
            ).fetchone()[0]
        finally:
            connection.close()

        return LearningProgress(
            document_count=document_count,
            question_count=question_count,
            note_count=note_count,
            concept_count=concept_count,
        )
