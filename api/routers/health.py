from fastapi import APIRouter, Depends, Request
from api.dependencies import get_optimizer, get_llm_type
from api.schemas.response import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    request: Request,
    optimizer=Depends(get_optimizer),
    llm_type: str = Depends(get_llm_type),
) -> HealthResponse:
    summary = optimizer.get_summary()
    version = summary.get("current_version", optimizer.store.current_version())
    return HealthResponse(
        status="ok",
        llm_type=llm_type,
        skill_doc_version=version,
    )
