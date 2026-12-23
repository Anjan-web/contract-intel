import logging
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response

from contract_intel import __version__
from contract_intel.api import documents, extraction, health, qa, risks, search
from contract_intel.config import get_settings
from contract_intel.logging import configure_logging, request_id_ctx

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    app = FastAPI(
        title="Contract Intelligence API",
        version=__version__,
        # Hide interactive docs in production.
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None,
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
    return app


app = create_app()
