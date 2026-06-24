from fastapi import Request
from fastapi.responses import JSONResponse


class AgentError(Exception):
    """LangGraph 그래프 실행 중 복구 불가 에러 → HTTP 500."""
    def __init__(self, detail: str):
        self.detail = detail
        super().__init__(detail)


class AgentNotReadyError(Exception):
    """앱이 아직 초기화되지 않은 상태에서 요청이 들어온 경우 → HTTP 503."""
    pass


async def agent_error_handler(request: Request, exc: AgentError) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": exc.detail, "type": "agent_error"},
    )


async def agent_not_ready_handler(request: Request, exc: AgentNotReadyError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Agent is not initialized yet", "type": "agent_not_ready"},
    )
