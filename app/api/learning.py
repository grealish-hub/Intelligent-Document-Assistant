"""学习中心 HTTP 适配，复用现有学习服务。"""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.application import create_learning_service, create_learning_consolidation_service
from app.api.questions import acquire_session, release_session

router = APIRouter(prefix='/api/learning')


class NoteRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20000)
    document_id: str | None = None


class ConceptRequest(BaseModel):
    name: str = Field(min_length=1, max_length=500)
    summary: str = Field(min_length=1, max_length=20000)
    user_understanding: str = Field(min_length=1, max_length=20000)


class CutoffRequest(BaseModel):
    cutoff: str
    record_types: list[Literal['episode', 'concept', 'note']] = Field(default_factory=list)


class ConsolidationRequest(BaseModel):
    summary: str = Field(min_length=1, max_length=20000)
    source_episode_ids: list[int] = Field(min_length=1, max_length=20)


class ArchiveRequest(BaseModel):
    session_id: str
    consolidation_id: int
    episode_ids: list[int] = Field(min_length=1, max_length=100)
    confirmed: bool


def parse_cutoff(text: str) -> datetime:
    text = text.strip()
    try:
        result = datetime.fromisoformat(text.replace('Z', '+00:00'))
    except ValueError:
        raise HTTPException(400, '日期格式无效，请使用 YYYY-MM-DD 或带时区的 ISO 日期时间。')
    if len(text) == 10 and result.tzinfo is None:
        return result.replace(tzinfo=timezone.utc)
    if result.tzinfo is None or result.utcoffset() is None:
        raise HTTPException(400, '日期时间必须包含时区。')
    return result


@router.get('/overview')
def overview():
    service = create_learning_service()
    return {'progress': asdict(service.get_progress()),
            'suggestions': [asdict(item) for item in service.get_suggestions()],
            'notes': [asdict(item) for item in service.list_recent_notes(limit=10)],
            'concepts': [asdict(item) for item in service.list_recent_concepts(limit=10)],
            'episodes': [asdict(item) for item in service.list_recent_episodes(limit=10)]}


@router.post('/notes')
def note(request: NoteRequest):
    if not request.content.strip():
        raise HTTPException(400, '笔记内容不能为空。')
    return {'id': create_learning_service().record_note(request.content.strip(), request.document_id.strip() if request.document_id and request.document_id.strip() else None)}


@router.post('/concepts')
def concept(request: ConceptRequest):
    values = [request.name.strip(), request.summary.strip(), request.user_understanding.strip()]
    if not all(values):
        raise HTTPException(400, '概念名称、总结和理解均不能为空。')
    return {'id': create_learning_service().record_concept(*values)}


@router.get('/review')
def review():
    return {'items': [asdict(item) for item in create_learning_service().get_concept_review_items()]}


@router.get('/report')
def report():
    with TemporaryDirectory(prefix='learning-report-') as directory:
        path = create_learning_service().export_report(Path(directory) / 'learning-report.json')
        content = path.read_bytes()
    return Response(content, media_type='application/json', headers={'Content-Disposition': 'attachment; filename="learning-report.json"'})


@router.post('/memories/preview')
def preview(request: CutoffRequest):
    return {'records': [asdict(item) for item in create_learning_service().preview_older_memories(parse_cutoff(request.cutoff), request.record_types)]}


@router.post('/memories/draft')
def draft(request: CutoffRequest):
    result = create_learning_consolidation_service().draft_episode_consolidation(parse_cutoff(request.cutoff))
    return {'summary': result.summary, 'source_episode_ids': result.source_record_ids}


@router.post('/memories/consolidations')
def save_consolidation(request: ConsolidationRequest):
    if not request.summary.strip():
        raise HTTPException(400, '摘要不能为空。')
    return {'id': create_learning_service().save_memory_consolidation(request.summary.strip(), request.source_episode_ids)}


@router.get('/memories/consolidations')
def consolidations():
    return {'items': [asdict(item) for item in create_learning_service().list_recent_memory_consolidations()]}


@router.get('/memories/consolidations/{consolidation_id}/sources')
def sources(consolidation_id: int):
    return {'items': [asdict(item) for item in create_learning_service().list_consolidation_source_episodes(consolidation_id)]}


@router.get('/memories/archived')
def archived():
    return {'items': [asdict(item) for item in create_learning_service().list_archived_episodes()]}


@router.post('/memories/archive')
def archive(request: ArchiveRequest):
    if not request.confirmed:
        raise HTTPException(400, '请确认归档选中的问答。')
    session = acquire_session(request.session_id)
    try:
        create_learning_service().archive_episodes(request.consolidation_id, request.episode_ids)
        if session.service is not None:
            session.service.clear_session()
    finally:
        release_session(session)
    return {'status': 'ok'}


@router.post('/memories/archived/{episode_id}/restore')
def restore(episode_id: int):
    create_learning_service().restore_episode(episode_id)
    return {'status': 'ok'}
