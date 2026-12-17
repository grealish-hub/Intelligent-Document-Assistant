"""基于本地 Chroma 的向量索引与向量检索实现。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """某个 Chroma 集合中一份已索引源文档的摘要。"""

    document_id: str
    source_file: str
    chunk_count: int


@dataclass(frozen=True, slots=True)
class DeletedIndexedDocument:
    """从 Chroma 删除一份文档后保留的清理信息。"""

    document_id: str
    chunk_count: int
    source_paths: tuple[Path, ...]


class ChromaVectorRetriever:
    """管理本地 Chroma 文本块，并提供向量检索与索引管理能力。"""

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

    @staticmethod
    def list_collection_names(
        persist_directory: str | Path = "data/chroma",
    ) -> list[str]:
        """读取本地 Chroma 中已有集合名，不创建新的默认集合。"""
        client = chromadb.PersistentClient(path=str(Path(persist_directory)))
        collections = client.list_collections()
        names = [
            name
            for collection in collections
            for name in [
                collection if isinstance(collection, str) else getattr(collection, "name", None)
            ]
            if isinstance(name, str) and name.strip()
        ]
        return sorted(set(names))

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

    def load_indexed_chunks(self) -> list[Document]:
        """只读地取回当前集合的全部文本块，供本地词法检索建立索引。

        该方法不执行向量查询，也不会写入或删除 Chroma 数据。返回时按稳定的
        ``document_id`` 与 ``chunk_index`` 排序，避免 Chroma 内部返回顺序影响
        BM25 分数相同候选的展示顺序。
        """
        result = self.vector_store.get(include=["documents", "metadatas"])
        contents = result.get("documents") or []
        metadatas = result.get("metadatas") or []
        if len(contents) != len(metadatas):
            raise RuntimeError("Chroma 返回的文本块与 metadata 数量不一致。")

        chunks: list[Document] = []
        for content, metadata in zip(contents, metadatas, strict=True):
            if not isinstance(content, str):
                raise RuntimeError("Chroma 返回了非文本类型的文档内容。")
            if not isinstance(metadata, dict):
                raise RuntimeError("Chroma 返回了无效的文档 metadata。")
            chunks.append(Document(page_content=content, metadata=metadata))

        def sort_key(document: Document) -> tuple[str, int, str]:
            metadata = document.metadata
            document_id = metadata.get("document_id")
            chunk_index = metadata.get("chunk_index")
            section_path = metadata.get("section_path")
            return (
                document_id if isinstance(document_id, str) else "",
                chunk_index if type(chunk_index) is int else -1,
                section_path if isinstance(section_path, str) else "",
            )

        return sorted(chunks, key=sort_key)

    def list_indexed_documents(self) -> list[IndexedDocument]:
        """按文档 ID 汇总当前集合中的文本块，供管理界面展示。

        这里只读取每块本来就保存的 metadata；不依赖文件名猜测，也不读取
        文本正文，因此同名但内容不同的文档仍可被准确区分。
        """
        result = self.vector_store.get(include=["metadatas"])
        document_counts: dict[tuple[str, str], int] = {}
        for metadata in result.get("metadatas") or []:
            if not isinstance(metadata, dict):
                continue
            document_id = metadata.get("document_id")
            source_file = metadata.get("source_file")
            if not isinstance(document_id, str) or not document_id:
                continue
            if not isinstance(source_file, str) or not source_file:
                source_file = "未知来源"
            key = (document_id, source_file)
            document_counts[key] = document_counts.get(key, 0) + 1

        # 按（文件名，文档ID）字典序排序
        return [
            IndexedDocument(document_id, source_file, chunk_count)
            for (document_id, source_file), chunk_count in sorted(
                document_counts.items(), key=lambda item: (item[0][1], item[0][0])
            )
        ]

    def delete_document(self, document_id: str) -> DeletedIndexedDocument:
        """从当前集合精确删除文档块，并保留其来源路径供上层清理。"""
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id 不能为空。")
        normalized_id = document_id.strip()
        existing = self.vector_store.get(
            where={"document_id": normalized_id}, include=["metadatas"]
        )
        ids = existing.get("ids") or []
        if not ids:
            raise ValueError(f"当前集合中不存在文档 ID：{normalized_id}")
        source_paths = {
            Path(source_path)
            for metadata in existing.get("metadatas") or []
            if isinstance(metadata, dict)
            and isinstance((source_path := metadata.get("source_path")), str)
            and source_path.strip()
        }
        self.vector_store.delete(where={"document_id": normalized_id})
        return DeletedIndexedDocument(
            document_id=normalized_id,
            chunk_count=len(ids),
            source_paths=tuple(sorted(source_paths)),
        )

    def source_referenced_elsewhere(self, source_path: Path) -> bool:
        """检查其他集合是否仍保存相同的来源路径。"""
        client = chromadb.PersistentClient(path=str(Path(self.persist_directory)))
        expected = source_path.resolve()
        for item in client.list_collections():
            name = item if isinstance(item, str) else item.name
            if name == self.collection_name:
                continue
            collection = client.get_collection(name=name)
            result = collection.get(include=['metadatas'])
            for metadata in result.get('metadatas') or []:
                candidate = metadata.get('source_path') if isinstance(metadata, dict) else None
                if isinstance(candidate, str) and candidate and Path(candidate).resolve() == expected:
                    return True
        return False

    def as_retriever(self, k: int = 5) -> VectorStoreRetriever:
        """提供 LangChain 标准 Retriever，供需要其接口的调用方使用。"""
        return self.vector_store.as_retriever(search_kwargs={"k": k})
