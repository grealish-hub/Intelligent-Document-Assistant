"""根据原始问题生成多个检索查询。"""

import json
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


class MultiQueryExpander:
    """使用聊天模型将一个问题扩展为多个检索角度。"""

    def __init__(self, chat_model: BaseChatModel, query_count: int = 3) -> None:
        if query_count < 1:
            raise ValueError("query_count 必须大于 0。")

        self.chat_model = chat_model
        self.query_count = query_count

    def expand(self, question: str) -> list[str]:
        """生成固定数量、互不重复的检索查询。"""
        question = question.strip()
        if not question:
            raise ValueError("原始问题不能为空。")

        system_prompt = (
            "你是一名检索查询改写助手。"
            f"请根据原始问题生成 {self.query_count} 个不同角度的中文检索查询。"
            "这些查询应保持原始问题的含义，但使用不同措辞或关注不同子问题。"
            "不要回答问题，不要重复原始问题。"
            f"严格输出一个包含 {self.query_count} 个字符串的 JSON 数组，"
            "不要输出 Markdown 代码块、编号或其他说明。"
        )

        response = self.chat_model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"原始问题：{question}"),
            ]
        )

        if not isinstance(response.content, str):
            raise ValueError("查询扩展模型没有返回文本内容。")

        try:
            raw_queries: object = json.loads(response.content)
        except json.JSONDecodeError as exc:
            raise ValueError("查询扩展模型没有返回合法的 JSON 数组。") from exc

        if not isinstance(raw_queries, list):
            raise ValueError("查询扩展结果必须是 JSON 数组。")

        queries: list[str] = []

        for item in raw_queries:
            if not isinstance(item, str):
                raise ValueError("查询扩展数组中的每一项都必须是字符串。")

            query = item.strip()
            if query and query != question and query not in queries:
                queries.append(query)

        if len(queries) != self.query_count:
            raise ValueError(
                f"需要 {self.query_count} 个有效且不重复的扩展查询，"
                f"实际得到 {len(queries)} 个。"
            )

        return queries
