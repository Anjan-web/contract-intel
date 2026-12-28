from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from contract_intel import metrics
from contract_intel.config import Settings, get_settings

router = APIRouter(tags=["operations"])


def _enabled(settings: Annotated[Settings, Depends(get_settings)]) -> Settings:
    if not settings.metrics_enabled:
        raise HTTPException(status_code=404, detail="not found")
    return settings


@router.get("/metrics", include_in_schema=False)
def prometheus(_settings: Annotated[Settings, Depends(_enabled)]) -> Response:
    """Request and model-usage counters in the Prometheus text format."""
    return Response(metrics.render_prometheus(), media_type="text/plain; version=0.0.4")


@router.get("/usage")
def usage(settings: Annotated[Settings, Depends(_enabled)]) -> dict[str, object]:
    """Language-model calls, tokens, latency and estimated cost since the server started."""
    return {
        "environment": settings.environment,
        "llm": metrics.llm_summary(settings.llm_price_in_per_m, settings.llm_price_out_per_m),
    }


@router.get("/config")
def public_config(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, object]:
    """What the web app needs to know: the demo notice and the upload limits. Nothing secret."""
    return {
        "demo_mode": settings.demo_mode,
        "max_upload_mb": settings.max_upload_mb,
        "max_pages": settings.max_pages,
    }
