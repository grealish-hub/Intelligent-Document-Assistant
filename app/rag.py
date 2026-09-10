"""最小 RAG 服务：文本块建库与相似度检索。

本阶段刻意不包含 LLM 生成或 LangGraph。先确认“文档块能被正确索引和找到”，
之后再把检索和回答分别封装成工作流节点。
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever


class DocumentRAG:
    """管理本地 Chroma 向量库中的文档文本块。"""

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: str = "data/chroma",
        collection_name: str = "learning_documents",
    ) -> None:
        self.embeddings = embeddings
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        # Chroma 会在目录不存在时创建它，并在写入后自动持久化。
        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory,
        )

    def index_documents(self, documents: list[Document]) -> int:
        """将已处理的文本块写入 Chroma，并返回写入数量。"""
        if not documents:
            raise ValueError("没有可索引的文本块。")

        ids: list[str] = []

        for document in documents:
            document_id = document.metadata.get("document_id")
            chunk_index = document.metadata.get("chunk_index")

            if not isinstance(document_id, str) or not document_id:
                raise ValueError("每个文本块都必须包含非空的 document_id。")
            if type(chunk_index) is not int:
                raise ValueError("每个文本块都必须包含整数类型的 chunk_index。")

            ids.append(f"{document_id}_chunk_{chunk_index}")

        if len(ids) != len(set(ids)):
            raise ValueError("本次索引的文本块 ID 重复。")

        # 删除旧的文本块，避免重复索引。
        document_ids = {document.metadata["document_id"] for document in documents}

        for document_id in document_ids:
            self.vector_store.delete(where={"document_id": document_id})

        self.vector_store.add_documents(documents, ids=ids)
        return len(documents)

    def retrieve(self, question: str, k: int = 5) -> list[Document]:
        """返回与问题最相近的文本块，不暴露底层检索分数。"""
        return [
            document for document, _score in self.retrieve_with_scores(question, k=k)
        ]

    def retrieve_with_scores(
        self,
        question: str,
        k: int = 5,
    ) -> list[tuple[Document, float]]:
        """返回文本块及其原始向量距离，供排序和引用功能使用。"""
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空。")
        if k < 1:
            raise ValueError("k 必须大于 0。")

        results = self.vector_store.similarity_search_with_score(question, k=k)
        return [(document, float(score)) for document, score in results]

    def as_retriever(self, k: int = 5) -> VectorStoreRetriever:
        """提供 LangChain 标准 Retriever，供下一阶段的问答链/图节点使用。"""
        return self.vector_store.as_retriever(search_kwargs={"k": k})
