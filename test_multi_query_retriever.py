"""手工验证多查询扩展检索。"""

from __future__ import annotations

import sys
import time

from app.models import get_chat_model, get_embeddings
from app.multi_query_retriever import MultiQueryRetriever
from app.query_expansion import MultiQueryExpander
from app.rag import DocumentRAG


def main() -> None:
    if len(sys.argv) != 2:
        print('用法：python test_multi_query_retriever.py "原始问题"')
        raise SystemExit(1)

    question = sys.argv[1]

    rag = DocumentRAG(get_embeddings())
    expander = MultiQueryExpander(
        chat_model=get_chat_model(),
        query_count=3,
    )
    retriever = MultiQueryRetriever(
        rag=rag,
        expander=expander,
        per_query_k=10,
    )

    print(
        "正在生成扩展查询并执行多路向量检索……",
        flush=True,
    )
    started_at = time.perf_counter()
    results = retriever.retrieve_with_scores(question, final_k=10)
    elapsed_seconds = time.perf_counter() - started_at

    print(f"原始问题：{question}")
    print(f"检索耗时：{elapsed_seconds:.1f} 秒")
    print(f"合并去重后返回 {len(results)} 个候选块。")
    print()

    for index, (document, distance) in enumerate(results, start=1):
        metadata = document.metadata
        print(
            f"[{index}] distance={distance:.4f} | "
            f"chunk={metadata['chunk_index']} | "
            f"{metadata['source_file']}"
        )
        print(document.page_content[:300].replace("\n", " "))
        print("-" * 60)


if __name__ == "__main__":
    main()
