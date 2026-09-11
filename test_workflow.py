"""离线验证最小 RAG LangGraph 工作流。"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.rag import DocumentRAG
from app.workflow import build_rag_graph


class FakeDocumentRAG(DocumentRAG):
    """返回固定文档并记录检索参数的测试替身。"""

    def __init__(self, documents: list[Document]) -> None:
        self.documents = documents
        self.last_question: str | None = None
        self.last_k: int | None = None

    def retrieve(self, question: str, k: int = 5) -> list[Document]:
        """记录检索调用并返回固定文档。

        Args:
            question: 检索节点传入的问题。
            k: 检索节点要求返回的文本块数量。

        Returns:
            list[Document]: 测试提前准备好的固定文档。
        """
        self.last_question = question
        self.last_k = k
        return self.documents[:k]


def main() -> None:
    """运行一次不访问向量数据库和远程模型的工作流测试。"""
    question = "多头注意力机制有什么作用？"
    documents = [
        Document(
            page_content="多头注意力由多个注意力头并行处理输入。",
            metadata={
                "source_file": "transformer.md",
                "section_path": "注意力机制 / 多头注意力",
                "chunk_index": 3,
            },
        ),
        Document(
            page_content="不同的注意力头可以学习不同位置和特征之间的关系。",
            metadata={
                "source_file": "transformer.md",
                "section_path": "注意力机制 / 多头注意力",
                "chunk_index": 4,
            },
        ),
    ]

    rag = FakeDocumentRAG(documents)
    chat_model = FakeListChatModel(
        responses=["不同注意力头可以并行关注不同类型的关系。[资料1][资料2]"]
    )
    graph = build_rag_graph(
        rag,
        chat_model,
        retrieve_k=2,
        max_context_characters=1000,
    )

    result = graph.invoke({"question": question})

    assert rag.last_question == question
    assert rag.last_k == 2
    assert result["documents"] == documents
    assert "[资料1]" in result["context"]
    assert "[资料2]" in result["context"]
    assert result["answer"] == (
        "不同注意力头可以并行关注不同类型的关系。[资料1][资料2]"
    )
    assert result["citations"] == [
        {
            "source_file": "transformer.md",
            "section_path": "注意力机制 / 多头注意力",
            "chunk_index": 3,
        },
        {
            "source_file": "transformer.md",
            "section_path": "注意力机制 / 多头注意力",
            "chunk_index": 4,
        },
    ]

    print("工作流离线测试通过。")
    print(f"问题：{result['question']}")
    print(f"回答：{result['answer']}")
    print(f"引用：{result['citations']}")


if __name__ == "__main__":
    main()
