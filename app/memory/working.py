"""单个浏览器会话使用的短期工作记忆。"""

from __future__ import annotations

from collections import deque

from app.memory.models import WorkingMemoryTurn


class WorkingMemory:
    """管理容量受限、先进先出的当前会话状态。"""

    def __init__(self, max_turns: int = 5) -> None:
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns 必须是正整数。")

        self.max_turns = max_turns
        self.current_document_id: str | None = None
        self.learning_task: str | None = None
        self._turns: deque[WorkingMemoryTurn] = deque(maxlen=max_turns)

    def set_current_document(self, document_id: str | None) -> None:
        """设置当前学习文档；传入 ``None`` 表示清除。"""
        if document_id is not None and (
            not isinstance(document_id, str) or not document_id.strip()
        ):
            raise ValueError("document_id 必须是非空字符串或 None。")
        self.current_document_id = document_id

    def set_learning_task(self, learning_task: str | None) -> None:
        """设置临时学习任务；传入 ``None`` 表示清除。"""
        if learning_task is not None and (
            not isinstance(learning_task, str) or not learning_task.strip()
        ):
            raise ValueError("learning_task 必须是非空字符串或 None。")
        self.learning_task = learning_task

    def add_turn(self, turn: WorkingMemoryTurn) -> None:
        """追加一轮问答；容量已满时自动淘汰最早轮次。"""
        if not isinstance(turn, WorkingMemoryTurn):
            raise TypeError("turn 必须是 WorkingMemoryTurn。")
        if not turn.question.strip():
            raise ValueError("工作记忆中的 question 不能为空。")
        if not turn.answer.strip():
            raise ValueError("工作记忆中的 answer 不能为空。")
        self._turns.append(turn)

    def list_recent_turns(self, limit: int | None = None) -> list[WorkingMemoryTurn]:
        """按新到旧返回当前会话中的问答轮次。"""
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("limit 必须是正整数或 None。")
        recent_turns = list(reversed(self._turns))
        return recent_turns if limit is None else recent_turns[:limit]

    def clear(self) -> None:
        """清空当前文档、临时任务和所有会话问答。"""
        self.current_document_id = None
        self.learning_task = None
        self._turns.clear()
