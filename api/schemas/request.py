from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., description="사용자 질문")
    skill_doc: str = Field(default="", description="탐색 전략 문서 (비워두면 서버 현재 문서 사용)")
    thread_id: str = Field(default="default", description="멀티턴 세션 ID")


class SessionRequest(BaseModel):
    queries: list[str] = Field(..., description="순서대로 실행할 질문 목록")
    thread_id: str = Field(default="default", description="대화 컨텍스트를 유지할 세션 ID")
