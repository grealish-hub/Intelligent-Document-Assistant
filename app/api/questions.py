"""问答接口和单进程、按浏览器标签隔离的工作记忆。"""

from dataclasses import asdict, dataclass, field
from threading import Lock, RLock
from time import monotonic
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.application import EmptyDocumentCollectionError, QuestionAnswerAppConfig, create_question_answer_service

router = APIRouter(prefix='/api/questions')
SESSION_TTL = 3600


@dataclass
class Session:
    lock: Lock = field(default_factory=Lock)
    config: QuestionAnswerAppConfig | None = None
    service: object | None = None
    touched: float = field(default_factory=monotonic)
    users: int = 0


_sessions: dict[str, Session] = {}
_guard = RLock()


def cleanup_sessions(*, all_sessions: bool = False) -> None:
    with _guard:
        for token, session in list(_sessions.items()):
            if session.users == 0 and (all_sessions or monotonic() - session.touched > SESSION_TTL):
                del _sessions[token]


def acquire_session(token: str) -> Session:
    with _guard:
        session = _sessions.get(token)
        if session is None:
            raise HTTPException(404, '会话已失效，请开始新对话。')
        session.users += 1
    session.lock.acquire()
    return session


def release_session(session: Session) -> None:
    with _guard:
        session.touched = monotonic()
        session.users -= 1
        session.lock.release()


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=10000)
    collection: str = Field(min_length=1, max_length=512)
    retriever_mode: Literal['vector', 'bm25', 'hybrid'] = 'vector'
    use_semantic_memory: bool = False
    use_consolidated_memory: bool = False


@router.post('/sessions')
def create_session():
    cleanup_sessions()
    token = uuid4().hex
    with _guard:
        _sessions[token] = Session()
    return {'session_id': token}


@router.post('/ask')
def ask(request: AskRequest):
    if not request.question.strip() or not request.collection.strip():
        raise HTTPException(400, '问题和集合名不能为空。')
    session = acquire_session(request.session_id)
    try:
        config = QuestionAnswerAppConfig(collection_name=request.collection.strip(),
            retriever_mode=request.retriever_mode, use_semantic_memory=request.use_semantic_memory,
            use_consolidated_memory=request.use_consolidated_memory)
        if session.service is None or session.config != config:
            service = create_question_answer_service(config)
            session.service, session.config = service, config
        result = session.service.ask(request.question)
        return asdict(result)
    except EmptyDocumentCollectionError as error:
        raise HTTPException(400, str(error)) from error
    finally:
        release_session(session)


@router.post('/sessions/{session_id}/clear')
def clear(session_id: str):
    session = acquire_session(session_id)
    try:
        if session.service is not None:
            session.service.clear_session()
        return {'status': 'ok'}
    finally:
        release_session(session)
