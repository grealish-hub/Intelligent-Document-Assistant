"""同一上传副本被多个 Chroma 集合引用时的删除边界。"""

import unittest
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.documents.indexing_service import DocumentIndexingService
from app.retrieval.retrievers.chroma import ChromaVectorRetriever


class FixedEmbeddings(Embeddings):
    def embed_documents(self, texts): return [[1.0, 0.0] for _ in texts]
    def embed_query(self, text): return [1.0, 0.0]


def run_case(directory):
    root = Path(directory)
    upload_root = root / 'uploads'
    document_id = 'doc_test'
    path = upload_root / document_id / 'sample.md'
    path.parent.mkdir(parents=True)
    path.write_text('测试', encoding='utf-8')
    metadata = {'document_id': document_id, 'chunk_index': 0, 'source_file': path.name, 'source_path': str(path)}
    first = ChromaVectorRetriever(FixedEmbeddings(), str(root / 'chroma'), 'first_test')
    second = ChromaVectorRetriever(FixedEmbeddings(), str(root / 'chroma'), 'second_test')
    first.index_documents([Document(page_content='测试', metadata=metadata)])
    second.index_documents([Document(page_content='测试', metadata=metadata)])
    service = DocumentIndexingService(None, first, None)
    result = service.delete_document(document_id, upload_directory=upload_root)
    assert result.chunk_count == 1
    assert path.exists()
    assert len(second.list_indexed_documents()) == 1
    service = DocumentIndexingService(None, second, None)
    service.delete_document(document_id, upload_directory=upload_root)
    assert not path.exists()


class CrossCollectionUploadTests(unittest.TestCase):
    def test_preserves_shared_copy_until_last_collection_removes_it(self):
        # 子进程退出后释放 Windows 上的 Chroma 文件句柄。
        with TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, '-m', 'tests.test_cross_collection_upload', directory], capture_output=True, text=True, timeout=90)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        run_case(sys.argv[1])
    else:
        unittest.main()
