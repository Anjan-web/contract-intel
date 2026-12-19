from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from contract_intel import __version__
from contract_intel.config import Settings, get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str


@router.get("/health", response_model=HealthResponse)
def health(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    """Liveness probe. Readiness with a DB check arrives in Module 2."""
    return HealthResponse(status="ok", version=__version__, environment=settings.environment)
