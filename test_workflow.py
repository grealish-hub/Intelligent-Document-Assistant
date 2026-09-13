"""离线验证最小 RAG LangGraph 工作流。"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.memory import MemoryStore, WorkingMemory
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
    with TemporaryDirectory() as temporary_directory:
        memory_store = MemoryStore(Path(temporary_directory) / "memory.db")
        memory_store.initialize()
        working_memory = WorkingMemory(max_turns=1)
        graph = build_rag_graph(
            rag,
            chat_model,
            retrieve_k=2,
            max_context_characters=1000,
            memory_store=memory_store,
            working_memory=working_memory,
        )

        result = graph.invoke({"question": question})
        episodes = memory_store.list_recent_episodes()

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
        assert result["episode_id"] == 1
        assert len(episodes) == 1
        assert episodes[0].question == question
        assert episodes[0].answer == result["answer"]
        assert episodes[0].citations[1].chunk_index == 4
        assert episodes[0].created_at.tzinfo is not None
        assert working_memory.list_recent_turns()[0].question == question
        assert working_memory.list_recent_turns()[0].answer == result["answer"]

        follow_up_question = "位置编码有什么作用？"
        follow_up_result = graph.invoke({"question": follow_up_question})
        episodes = memory_store.list_recent_episodes()
        working_turns = working_memory.list_recent_turns()
        assert len(episodes) == 2
        assert episodes[0].question == follow_up_question
        assert len(working_turns) == 1
        assert working_turns[0].question == follow_up_question
        assert working_turns[0].answer == follow_up_result["answer"]

    stateless_graph = build_rag_graph(
        rag,
        FakeListChatModel(responses=["无记忆模式回答。[资料1]"]),
        retrieve_k=1,
        max_context_characters=1000,
    )
    stateless_result = stateless_graph.invoke({"question": question})
    assert stateless_result["answer"] == "无记忆模式回答。[资料1]"
    assert "episode_id" not in stateless_result

    working_only_memory = WorkingMemory()
    working_only_graph = build_rag_graph(
        rag,
        FakeListChatModel(responses=["仅工作记忆模式回答。[资料1]"]),
        retrieve_k=1,
        max_context_characters=1000,
        working_memory=working_only_memory,
    )
    working_only_result = working_only_graph.invoke({"question": question})
    assert "episode_id" not in working_only_result
    assert working_only_memory.list_recent_turns()[0].question == question

    print("工作流离线测试通过。")
    print(f"问题：{result['question']}")
    print(f"回答：{result['answer']}")
    print(f"引用：{result['citations']}")
    print(f"情景记忆 ID：{result['episode_id']}")


if __name__ == "__main__":
    main()
