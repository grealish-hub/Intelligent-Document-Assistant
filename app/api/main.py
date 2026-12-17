"""本机 HTTP 接口入口；业务服务将在后续阶段逐步接入。"""

from contextlib import asynccontextmanager
import asyncio
from contextlib import suppress
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import AuthenticationError
from app.api.documents import cleanup_uploads, router
from app.api.questions import cleanup_sessions, router as questions_router
from app.api.learning import router as learning_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async def expire_uploads():
        while True:
            await asyncio.sleep(60)
            cleanup_uploads()
            cleanup_sessions()

    task = asyncio.create_task(expire_uploads())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        cleanup_uploads(all_uploads=True)
        cleanup_sessions(all_sessions=True)

app = FastAPI(title="智能文档助手 API", lifespan=lifespan)
app.include_router(router)
app.include_router(questions_router)
app.include_router(learning_router)


@app.exception_handler(AuthenticationError)
async def authentication_error(_request: Request, _error: AuthenticationError):
    return JSONResponse(status_code=503, content={"detail": "模型服务认证失败，请检查服务配置。"})


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, error: Exception):
    logging.getLogger(__name__).error('接口处理失败：%s', type(error).__name__)
    return JSONResponse(status_code=500, content={"detail": "操作失败，请检查本地服务日志。"})


@app.get("/api/health")
def health() -> dict[str, str]:
    """返回接口进程的状态，不检查外部服务或用户数据。"""
    return {"status": "ok"}
