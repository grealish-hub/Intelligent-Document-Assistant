"""最小 RAG LangGraph 工作流。"""

from __future__ import annotations

from typing import NotRequired, Protocol, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.rag import DocumentRAG


class Citation(TypedDict):
    """回答中一条可展示的文档引用。"""

    source_file: str
    section_path: str
    chunk_index: int


class RAGState(TypedDict):
    """检索节点与生成节点共享的状态。"""

    question: str
    documents: NotRequired[list[Document]]
    context: NotRequired[str]
    answer: NotRequired[str]
    citations: NotRequired[list[Citation]]


class _RetrieveNode(Protocol):
    """检索节点需要满足的调用接口。"""

    def __call__(self, state: RAGState) -> dict[str, list[Document]]: ...


class _GenerateNode(Protocol):
    """生成节点需要满足的调用接口。"""

    def __call__(self, state: RAGState) -> dict[str, object]: ...


def build_context(
    documents: list[Document],
    max_characters: int = 6000,
) -> tuple[str, list[Citation]]:
    """将文本块组装为长度受控的模型上下文和引用列表。

    Args:
        documents: 按检索顺序排列的候选文本块。
        max_characters: 上下文允许使用的最大字符数，包含来源标题和分隔符。

    Returns:
        tuple[str, list[Citation]]: 发送给聊天模型的编号上下文，以及与其资料编号顺序一致的结构化引用列表。

    Raises:
        ValueError: 字符上限无效，或文本块缺少引用所需的 metadata 时抛出。
    """
    if max_characters < 1:
        raise ValueError("max_characters 必须大于 0。")

    context_parts: list[str] = []
    citations: list[Citation] = []
    remaining_characters = max_characters

    for document in documents:
        content = document.page_content.strip()
        if not content:
            continue

        source_file = document.metadata.get("source_file")
        section_path = document.metadata.get("section_path")
        chunk_index = document.metadata.get("chunk_index")

        if not isinstance(source_file, str) or not source_file:
            raise ValueError("文本块缺少有效的 source_file。")
        if not isinstance(section_path, str) or not section_path:
            raise ValueError("文本块缺少有效的 section_path。")
        if type(chunk_index) is not int:
            raise ValueError("文本块缺少整数类型的 chunk_index。")

        citation_number = len(citations) + 1
        separator = "\n\n" if context_parts else ""
        prefix = (
            f"[资料{citation_number}]\n"
            f"来源：{source_file}\n"
            f"章节：{section_path}\n"
            f"正文："
        )
        available_content_length = (
            remaining_characters - len(separator) - len(prefix)
        )

        if available_content_length < 1:
            break

        included_content = content[:available_content_length].rstrip()
        if not included_content:
            break

        context_parts.append(f"{separator}{prefix}{included_content}")
        citations.append(
            {
                "source_file": source_file,
                "section_path": section_path,
                "chunk_index": chunk_index,
            }
        )
        remaining_characters -= len(separator) + len(prefix) + len(included_content)

        if len(included_content) < len(content):
            break

    return "".join(context_parts), citations


def create_retrieve_node(
    rag: DocumentRAG,
    k: int = 5,
) -> _RetrieveNode:
    """创建一个从图状态中读取问题的检索节点。

    Args:
        rag: 执行单路向量检索的文档 RAG 服务。
        k: 每次检索返回的最相关文本块数量。

    Returns:
        _RetrieveNode: LangGraph 可调用的检索节点；节点返回只包含
        `documents` 的局部状态。

    Raises:
        ValueError: `k` 小于 1 时抛出。
    """
    if k < 1:
        raise ValueError("k 必须大于 0。")

    def retrieve_node(state: RAGState) -> dict[str, list[Document]]:
        question = state.get("question", "").strip()
        if not question:
            raise ValueError("工作流状态中的 question 不能为空。")

        documents = rag.retrieve(question, k=k)
        return {"documents": documents}

    return retrieve_node


def create_generate_node(
    chat_model: BaseChatModel,
    max_context_characters: int = 6000,
) -> _GenerateNode:
    """创建一个仅根据检索资料生成回答的节点。

    Args:
        chat_model: 用于根据问题和检索上下文生成回答的聊天模型。
        max_context_characters: 发送给聊天模型的最大上下文字符数。

    Returns:
        _GenerateNode: LangGraph 可调用的生成节点；节点返回 `context`、
            `answer` 和 `citations` 局部状态。

    Raises:
        ValueError: 上下文上限无效、问题为空，或模型未返回有效文本时抛出。
    """
    if max_context_characters < 1:
        raise ValueError("max_context_characters 必须大于 0。")

    def generate_node(state: RAGState) -> dict[str, object]:
        question = state.get("question", "").strip()
        if not question:
            raise ValueError("工作流状态中的 question 不能为空。")

        documents = state.get("documents", [])
        context, citations = build_context(
            documents,
            max_characters=max_context_characters,
        )

        if not context:
            return {
                "context": "",
                "answer": "没有检索到可用于回答该问题的资料。",
                "citations": [],
            }

        response = chat_model.invoke(
            [
                SystemMessage(
                    content=(
                        "你是一名文档问答助手。只能根据用户提供的资料回答，"
                        "不得编造资料中没有的事实。如果资料不足，应明确说明。"
                        "在对应结论后使用 [资料编号] 标注依据。"
                    )
                ),
                HumanMessage(
                    content=f"问题：{question}\n\n可用资料：\n{context}"
                ),
            ]
        )

        if not isinstance(response.content, str) or not response.content.strip():
            raise ValueError("问答模型没有返回有效的文本内容。")

        return {
            "context": context,
            "answer": response.content.strip(),
            "citations": citations,
        }

    return generate_node


def build_rag_graph(
    rag: DocumentRAG,
    chat_model: BaseChatModel,
    retrieve_k: int = 5,
    max_context_characters: int = 6000,
) -> CompiledStateGraph:
    """构建并编译最小文档问答工作流。

    Args:
        rag: 为检索节点提供基础向量检索能力的文档 RAG 服务。
        chat_model: 为生成节点提供回答能力的聊天模型。
        retrieve_k: 检索节点每次返回的文本块数量。
        max_context_characters: 生成节点可发送给模型的最大上下文字符数。

    Returns:
        CompiledStateGraph: 可通过 `invoke()` 执行的 LangGraph 工作流。

    Raises:
        ValueError: `retrieve_k` 或 `max_context_characters` 小于 1 时抛出。
    """
    graph_builder = StateGraph(RAGState)
    graph_builder.add_node(
        "retrieve",
        create_retrieve_node(rag, k=retrieve_k),
    )
    graph_builder.add_node(
        "generate",
        create_generate_node(
            chat_model,
            max_context_characters=max_context_characters,
        ),
    )

    graph_builder.add_edge(START, "retrieve")
    graph_builder.add_edge("retrieve", "generate")
    graph_builder.add_edge("generate", END)

    return graph_builder.compile()
