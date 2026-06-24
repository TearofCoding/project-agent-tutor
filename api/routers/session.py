import asyncio
import functools
from fastapi import APIRouter, Depends
from api.dependencies import get_graph, get_skill_doc
from api.errors import AgentError
from api.schemas.request import SessionRequest
from api.schemas.response import SessionResponse, SessionTurnResponse, RetrievedDocOut, PlanStepOut

router = APIRouter(tags=["session"])


@router.post("/session", response_model=SessionResponse)
async def session(
    body: SessionRequest,
    graph=Depends(get_graph),
    app_skill_doc: str = Depends(get_skill_doc),
) -> SessionResponse:
    """
    여러 질문을 같은 thread_id로 순차 실행한다.
    SqliteSaver 체크포인트로 대화 컨텍스트를 유지한다.
    """
    from agent.state import make_initial_state

    loop = asyncio.get_event_loop()
    config = {"configurable": {"thread_id": body.thread_id}}
    skill_doc = app_skill_doc
    turns: list[SessionTurnResponse] = []

    for query in body.queries:
        initial = make_initial_state(query, skill_doc=skill_doc)
        invoke_fn = functools.partial(graph.invoke, initial, config=config)

        try:
            result = await loop.run_in_executor(None, invoke_fn)
        except Exception as exc:
            raise AgentError(detail=f"[{query}] {exc}")

        skill_doc = result.get("skill_doc", skill_doc)

        turns.append(
            SessionTurnResponse(
                query=query,
                answer=result.get("answer", ""),
                score=result.get("score") or 0.0,
                rag_results=[RetrievedDocOut(**d) for d in result.get("rag_results", [])],
                sub_queries=[PlanStepOut(**s) for s in result.get("sub_queries", [])],
                retry_count=result.get("retry_count", 0),
            )
        )

    return SessionResponse(thread_id=body.thread_id, results=turns)
