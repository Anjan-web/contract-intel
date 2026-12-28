import logging
import mimetypes
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from contract_intel import __version__
from contract_intel.api import documents, extraction, health, qa, risks, search
from contract_intel.config import get_settings
from contract_intel.ingestion.service import fail_interrupted_documents
from contract_intel.logging import configure_logging, request_id_ctx
from contract_intel.retrieval.providers import get_session_factory

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"


def _register_mime_types() -> None:
    # Browsers refuse module scripts that are not served as JavaScript, and on Windows the
    # registry can map .js/.mjs to something else, so set them explicitly.
    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/javascript", ".mjs")
    mimetypes.add_type("text/css", ".css")
    mimetypes.add_type("font/woff2", ".woff2")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        with get_session_factory()() as session:
            stuck = fail_interrupted_documents(session)
        if stuck:
            logger.warning("marked %d interrupted document(s) as failed", stuck)
    except Exception:  # the database may not be up yet: /ready reports that, so do not crash
        logger.warning("could not check for interrupted documents", exc_info=True)
    yield


def create_app() -> FastAPI:
    _register_mime_types()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    app = FastAPI(
        title="Contract Intelligence API",
        version=__version__,
        # Hide interactive docs in production.
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_ctx.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["x-request-id"] = rid
        if response.headers.get("content-type") == "application/json":
            # Without a charset, Windows PowerShell 5.1 decodes UTF-8 as Latin-1 (curly quotes
            # turn into garbage), so say it explicitly.
            response.headers["content-type"] = "application/json; charset=utf-8"
        logger.info(
            "%s %s -> %s (%sms)", request.method, request.url.path, response.status_code, elapsed_ms
        )
        return response

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(extraction.router)
    app.include_router(qa.router)
    app.include_router(risks.router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/app/")

    app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
