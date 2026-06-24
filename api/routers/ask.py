import asyncio
import time
from fastapi import APIRouter, Depends
from api.dependencies import get_graph, get_optimizer, get_skill_doc
from api.errors import AgentError
from api.schemas.request import QueryRequest
from api.schemas.response import AgentResponse, RetrievedDocOut, PlanStepOut

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AgentResponse)
async def ask(
    body: QueryRequest,
    graph=Depends(get_graph),
    optimizer=Depends(get_optimizer),
    app_skill_doc: str = Depends(get_skill_doc),
) -> AgentResponse:
    from agent.state import make_initial_state

    skill_doc = body.skill_doc or app_skill_doc
    initial = make_initial_state(body.query, skill_doc=skill_doc)
    config = {"configurable": {"thread_id": body.thread_id}}
    loop = asyncio.get_event_loop()
    start = time.perf_counter()

    try:
        result = await loop.run_in_executor(
            None, lambda: graph.invoke(initial, config=config)
        )
        opt_result = await loop.run_in_executor(
            None,
            lambda: optimizer.run_cycle(
                query=body.query,
                answer=result.get("answer", ""),
                context=result.get("context", ""),
            ),
        )
    except Exception as exc:
        raise AgentError(detail=str(exc))

    elapsed = time.perf_counter() - start

    return AgentResponse(
        query=body.query,
        answer=result.get("answer", ""),
        score=opt_result["score"],
        skill_doc=opt_result["new_skill_doc"],
        elapsed=elapsed,
        accepted=opt_result.get("accepted", False),
        rag_results=[RetrievedDocOut(**d) for d in result.get("rag_results", [])],
        sub_queries=[PlanStepOut(**s) for s in result.get("sub_queries", [])],
        mcp_tool_calls=result.get("mcp_tool_calls", []),
        retry_count=result.get("retry_count", 0),
        error=result.get("error"),
    )
