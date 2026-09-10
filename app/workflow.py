"""最小 RAG LangGraph 工作流。"""

from __future__ import annotations

from typing import NotRequired, TypedDict

from langchain_core.documents import Document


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
