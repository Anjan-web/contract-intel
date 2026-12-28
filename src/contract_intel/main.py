import logging
import mimetypes
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from contract_intel import __version__, metrics
from contract_intel.api import documents, extraction, health, ops, qa, risks, search
from contract_intel.config import Settings, get_settings
from contract_intel.ingestion.service import fail_interrupted_documents
from contract_intel.logging import configure_logging, request_id_ctx
from contract_intel.retrieval.providers import get_session_factory
from contract_intel.security import RateLimiter, is_heavy, security_headers

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"
UNLIMITED_PATHS = {"/health", "/ready", "/metrics"}  # probes and scrapers must never be refused


def _client_key(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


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

    def current_settings() -> Settings:
        # Honours test overrides of get_settings, so tests can change the limits.
        return app.dependency_overrides.get(get_settings, get_settings)()  # type: ignore[no-any-return]

    general_limiter = RateLimiter(settings.rate_limit_per_min)
    heavy_limiter = RateLimiter(settings.rate_limit_heavy_per_min)
    global_limiter = RateLimiter(settings.rate_limit_global_heavy_per_min)

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_ctx.set(rid)
        start = time.perf_counter()
        path = request.url.path
        live = current_settings()
        general_limiter.per_minute = live.rate_limit_per_min  # follow the live settings
        heavy_limiter.per_minute = live.rate_limit_heavy_per_min
        global_limiter.per_minute = live.rate_limit_global_heavy_per_min
        try:
            refused: float | None = None
            if path not in UNLIMITED_PATHS:
                who = _client_key(request, live.trust_proxy_headers)
                allowed, wait = general_limiter.allow(who)
                if allowed and is_heavy(request.method, path):
                    allowed, wait = heavy_limiter.allow(f"heavy:{who}")
                    if allowed:  # one budget for everybody, so a crowd cannot drain a model quota
                        allowed, wait = global_limiter.allow("*")
                if not allowed:
                    refused = wait
            if refused is not None:
                metrics.record_rate_limited()
                response: Response = JSONResponse(
                    {"detail": "Too many requests. Please slow down and try again shortly."},
                    status_code=429,
                    headers={"Retry-After": str(max(1, round(refused)))},
                )
            else:
                response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        elapsed = time.perf_counter() - start
        response.headers["x-request-id"] = rid
        for name, value in security_headers(https=live.is_production, path=path).items():
            response.headers[name] = value
        if response.headers.get("content-type") == "application/json":
            # Without a charset, Windows PowerShell 5.1 decodes UTF-8 as Latin-1 (curly quotes
            # turn into garbage), so say it explicitly.
            response.headers["content-type"] = "application/json; charset=utf-8"
        route = request.scope.get("route")
        route_path = getattr(route, "path", None) or (
            "/app/*" if path.startswith("/app") else "other"
        )
        metrics.record_request(request.method, route_path, response.status_code, elapsed)
        logger.info(
            "%s %s -> %s (%sms)",
            request.method,
            path,
            response.status_code,
            round(elapsed * 1000, 1),
        )
        return response

    app.include_router(health.router)
    app.include_router(ops.router)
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
