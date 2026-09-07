"""最小 RAG 服务：PDF 建库与相似度检索。

本阶段刻意不包含 LLM 生成或 LangGraph。先确认“文档能被正确找到”，
之后再把检索和回答分别封装成工作流节点。
"""

from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentRAG:
    """管理本地 Chroma 向量库中的 PDF 文档。"""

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

    def index_pdf(self, pdf_path: str | Path) -> int:
        """加载一个 PDF，切分并写入向量库。

        返回写入的文本块数量。重复调用会将该 PDF 再次写入；后续实现
        文档管理功能时，我们会为其补充“按文件删除/重建索引”的能力。
        """
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到 PDF 文件：{path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"仅支持 PDF 文件，当前文件为：{path.name}")

        pages = PyPDFLoader(str(path)).load()
        if not pages:
            raise ValueError("PDF 中没有可读取的文本内容。")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
        )
        chunks = splitter.split_documents(pages)

        for chunk_index, chunk in enumerate(chunks):
            # PyPDFLoader 的 page 从 0 开始；界面展示时使用从 1 开始的页码。
            chunk.metadata.update(
                {
                    "source_file": path.name,
                    "source_path": str(path.resolve()),
                    "source_page": int(chunk.metadata.get("page", 0)) + 1,
                    "chunk_index": chunk_index,
                }
            )

        self.vector_store.add_documents(chunks)
        return len(chunks)

    def retrieve(self, question: str, k: int = 5) -> list[Document]:
        """返回与问题最相近的文本块，不在这里调用大模型。"""
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空。")
        if k < 1:
            raise ValueError("k 必须大于 0。")

        return self.vector_store.similarity_search(question, k=k)

    def as_retriever(self, k: int = 5) -> VectorStoreRetriever:
        """提供 LangChain 标准 Retriever，供下一阶段的问答链/图节点使用。"""
        return self.vector_store.as_retriever(search_kwargs={"k": k})
