"""手工验证多查询扩展。"""

from __future__ import annotations

import sys

from app.models import get_chat_model
from app.query_expansion import MultiQueryExpander


def main() -> None:
    if len(sys.argv) != 2:
        print('用法：python test_query_expansion.py "原始问题"')
        raise SystemExit(1)

    question = sys.argv[1]

    expander = MultiQueryExpander(
        chat_model=get_chat_model(),
        query_count=3,
    )
    queries = expander.expand(question)

    print(f"原始问题：{question}")
    print("扩展查询：")

    for index, query in enumerate(queries, start=1):
        print(f"{index}. {query}")


if __name__ == "__main__":
    main()