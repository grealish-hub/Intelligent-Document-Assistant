"""离线验证回答验收复用无记忆问答工作流。"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.answer_evaluation import evaluate_generated_answers, format_answer_evaluation
from app.retrieval_evaluation import RetrievalEvaluationCase


class FakeRetriever:
    """返回固定资料，不访问 Chroma 或网络。"""

    def retrieve(self, question: str, k: int = 5) -> list[Document]:
        assert question == "条文对应什么方？"
        return [
            Document(
                page_content="脉浮弱者，当以汗解，宜桂枝汤。",
                metadata={
                    "source_file": "伤寒论.md",
                    "section_path": "四七",
                    "chunk_index": 1,
                },
            )
        ][:k]


def main() -> None:
    """验证评测结果保留真实工作流生成的上下文、回答和引用。"""
    case = RetrievalEvaluationCase(
        "gui-zhi",
        "条文对应什么方？",
        "伤寒论.md",
        "四七",
    )
    results = evaluate_generated_answers(
        FakeRetriever(),
        FakeListChatModel(responses=["宜桂枝汤。[资料1]"]),
        [case],
        retrieve_k=3,
        max_context_characters=1000,
    )
    assert results[0].answer == "宜桂枝汤。[资料1]"
    assert "[资料1]" in results[0].context
    assert results[0].citations[0]["section_path"] == "四七"
    report = format_answer_evaluation(results, show_context=True)
    assert "预期章节：伤寒论.md > 四七" in report
    assert "实际发送上下文：" in report

    print("回答验收工作流离线测试通过。")


if __name__ == "__main__":
    main()
