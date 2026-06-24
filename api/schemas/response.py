from typing import Optional
from pydantic import BaseModel, Field


class RetrievedDocOut(BaseModel):
    content: str
    source: str
    doc_type: str
    rrf_score: float
    tool: str


class PlanStepOut(BaseModel):
    query: str
    rationale: str
    priority: int


class AgentResponse(BaseModel):
    query: str
    answer: str
    score: float = Field(description="품질 점수 (0.0 ~ 1.0)")
    skill_doc: str = Field(description="SkillOpt 적용 후 최신 탐색 전략 문서")
    elapsed: float = Field(description="처리 소요 시간 (초)")
    accepted: bool = Field(description="SkillOpt 편집 수락 여부")
    rag_results: list[RetrievedDocOut] = []
    sub_queries: list[PlanStepOut] = []
    mcp_tool_calls: list[dict] = []
    retry_count: int = 0
    error: Optional[str] = None


class SessionTurnResponse(BaseModel):
    query: str
    answer: str
    score: float = 0.0
    rag_results: list[RetrievedDocOut] = []
    sub_queries: list[PlanStepOut] = []
    retry_count: int = 0


class SessionResponse(BaseModel):
    thread_id: str
    results: list[SessionTurnResponse]


class HealthResponse(BaseModel):
    status: str
    llm_type: str
    skill_doc_version: int
