"""
api/app.py
──────────
FastAPI 앱 진입점.

[실행]
  uvicorn api.app:app --reload --host 0.0.0.0 --port 8000

[엔드포인트]
  POST /api/ask          — 단일 질문
  POST /api/session      — 멀티턴 세션
  GET  /health           — 헬스체크
  GET  /docs             — Swagger UI (자동 생성)
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
load_dotenv(os.path.join(ROOT, ".env"))

SKILL_DOC_PATH = os.path.join(ROOT, "skill_doc.md")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from main import build_llm
    from agent.nodes import set_llm
    from agent.graph import build_graph
    from agent.skillopt import SkillOptimizer

    llm = build_llm()
    set_llm(llm)

    app.state.graph = build_graph(llm=llm, checkpointed=True)
    app.state.optimizer = SkillOptimizer(llm=llm, base_dir=ROOT)
    app.state.llm_type = type(llm).__name__

    skill_doc_path = Path(SKILL_DOC_PATH)
    app.state.skill_doc = (
        skill_doc_path.read_text(encoding="utf-8") if skill_doc_path.exists() else ""
    )

    yield


def create_app() -> FastAPI:
    from api.errors import AgentError, AgentNotReadyError, agent_error_handler, agent_not_ready_handler
    from api.routers.ask import router as ask_router
    from api.routers.session import router as session_router
    from api.routers.health import router as health_router

    _app = FastAPI(
        title="Enterprise Doc Agent API",
        version="1.0.0",
        description="LangGraph RAG 에이전트를 HTTP API로 제공합니다.",
        lifespan=lifespan,
    )

    _app.add_exception_handler(AgentError, agent_error_handler)
    _app.add_exception_handler(AgentNotReadyError, agent_not_ready_handler)

    _app.include_router(ask_router, prefix="/api")
    _app.include_router(session_router, prefix="/api")
    _app.include_router(health_router)

    return _app


app = create_app()
