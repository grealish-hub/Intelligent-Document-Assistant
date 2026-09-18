"""离线验证基础检索评测规则。"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document

from app.retrieval_evaluation import (
    RetrievalEvaluationCase,
    evaluate_retrieval,
    format_retrieval_evaluation,
    load_retrieval_evaluation_cases,
)


class FakeRetriever:
    """按问题返回预设文档，不访问 Chroma 或 Embedding。"""

    def retrieve_with_scores(
        self, question: str, *, k: int
    ) -> list[tuple[Document, float]]:
        if question == "命中题":
            documents = [
                (
                    Document(
                        "正文",
                        metadata={
                            "source_file": "课程.md",
                            "section_path": "第一章 > 检索",
                            "chunk_index": 2,
                        },
                    ),
                    0.12,
                )
            ]
        else:
            documents = [
                (
                    Document(
                        "正文",
                        metadata={
                            "source_file": "其他.md",
                            "section_path": "附录",
                            "chunk_index": 0,
                        },
                    ),
                    0.88,
                )
            ]
        return documents[:k]


def main() -> None:
    """验证题集读取、Top-K 命中判断和报告内容。"""
    with TemporaryDirectory() as temporary_directory:
        path = Path(temporary_directory) / "benchmark.json"
        path.write_text(
            json.dumps(
                {
                    "cases": [
                        {
                            "id": "hit",
                            "question": "命中题",
                            "expected": {
                                "source_file": "课程.md",
                                "section_contains": "检索",
                            },
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cases = load_retrieval_evaluation_cases(path)

    cases.append(
        RetrievalEvaluationCase("miss", "未命中题", "课程.md", "检索")
    )
    results = evaluate_retrieval(FakeRetriever(), cases, k=3)
    assert [result.matched for result in results] == [True, False]
    assert results[0].hits[0].chunk_index == 2
    report = format_retrieval_evaluation(results)
    assert "命中=1/2 | Recall@K=50.0%" in report
    assert "[PASS] hit" in report
    assert "[MISS] miss" in report
    print("检索评测离线测试通过。")


if __name__ == "__main__":
    main()
