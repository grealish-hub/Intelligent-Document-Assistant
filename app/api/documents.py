"""文档库 HTTP 适配：上传暂存、结构分析和现有应用服务调用。"""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.application import (DocumentIndexingAppConfig, create_document_indexing_service,
                             create_learning_service, list_document_collection_names)
from app.documents import DocumentProcessor

router = APIRouter(prefix="/api/documents")
MAX_FILE_SIZE = 10 * 1024 * 1024
UPLOAD_TTL = 3600
_uploads: dict[str, tuple[TemporaryDirectory, Path, float]] = {}
_lock = RLock()


def cleanup_uploads(*, all_uploads: bool = False) -> None:
    """清理过期或所有暂存目录；不访问用户的持久数据目录。"""
    with _lock:
        for token, (directory, _, created) in list(_uploads.items()):
            if all_uploads or monotonic() - created > UPLOAD_TTL:
                directory.cleanup()
                del _uploads[token]


class IndexRequest(BaseModel):
    upload_id: str
    collection: str = Field(min_length=1, max_length=512)
    split_mode: Literal["markdown_headings", "plain_text"]


def _collection(value: str) -> str:
    value = value.strip()
    if not value:
        raise HTTPException(400, "集合名不能为空。")
    return value


@router.get('/collections')
def collections():
    return {"collections": list_document_collection_names()}


@router.get('/catalog')
def catalog(collection: str):
    service = create_document_indexing_service(DocumentIndexingAppConfig(collection_name=_collection(collection)))
    return {"documents": [asdict(item) for item in service.list_indexed_documents()]}


@router.post('/uploads')
async def upload(file: UploadFile = File(...)):
    cleanup_uploads()
    name = (file.filename or '').replace('\\', '/').split('/')[-1]
    if not name or Path(name).suffix.lower() != '.md' or name in ('.', '..'):
        raise HTTPException(400, '仅支持 Markdown 文件。')
    content = await file.read(MAX_FILE_SIZE + 1)
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(413, '文件不能超过 10 MB。')
    try:
        text = content.decode('utf-8')
    except UnicodeDecodeError:
        raise HTTPException(400, '文件必须使用 UTF-8 编码。')
    if not text.strip() or '\x00' in text:
        raise HTTPException(400, '文件内容为空或不是有效文本。')
    directory = TemporaryDirectory(prefix='document-upload-')
    try:
        path = Path(directory.name) / name
        path.write_bytes(content)
        analysis = DocumentProcessor.analyze_markdown_file(path)
        token = uuid4().hex
        with _lock:
            _uploads[token] = (directory, path, monotonic())
    except Exception:
        directory.cleanup()
        raise
    return {"upload_id": token, "filename": name, "analysis": asdict(analysis)}


@router.post('/index')
def index(request: IndexRequest):
    cleanup_uploads()
    with _lock:
        entry = _uploads.get(request.upload_id)
        if entry is None:
            raise HTTPException(404, '上传已失效，请重新选择文件。')
        directory, path, _ = entry
        service = create_document_indexing_service(DocumentIndexingAppConfig(collection_name=_collection(request.collection)))
        result = service.index_uploaded_markdown(path, split_mode=request.split_mode)
        del _uploads[request.upload_id]
        directory.cleanup()
    return {"document_id": result.document_id, "source_file": result.source_file,
            "structure_mode": result.structure_mode, "chunk_count": result.chunk_count,
            "indexed_count": result.indexed_count, "memory_warning": '索引已完成，但文档感知记忆保存失败。' if result.memory_warning else None}


@router.get('/perception/{document_id}')
def perception(document_id: str):
    result = create_learning_service().get_document_perception(document_id)
    return {"perception": asdict(result) if result else None}


@router.delete('/{document_id}')
def delete(document_id: str, collection: str):
    service = create_document_indexing_service(DocumentIndexingAppConfig(collection_name=_collection(collection)))
    result = service.delete_document(document_id)
    return {"document_id": result.document_id, "chunk_count": result.chunk_count,
            "cleanup_warning": '索引已删除，但上传副本清理失败。' if result.cleanup_warning else None}
