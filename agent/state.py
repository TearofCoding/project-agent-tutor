"""
agent/state.py
──────────────
LangGraph AgentState 완전 구현.

[LangGraph에서 State란?]
LangGraph의 모든 노드는 State를 인자로 받아 State의 일부를 반환합니다.
  def plan_node(state: AgentState) -> dict:
      return {"sub_queries": [...]}   # ← 이 필드만 덮어씀

반환된 dict는 현재 State에 "병합(merge)"됩니다.
병합 방식은 필드마다 다르게 지정할 수 있으며 이를 "Reducer"라 합니다.

[이 파일에서 다루는 핵심 개념]
  1. TypedDict vs Pydantic — 왜 TypedDict를 선택하는가
  2. last-write-wins  — 기본 병합 방식 (일반 필드)
  3. Annotated reducer — messages 같은 누적 필드
  4. custom reducer   — 점수 최댓값 유지, 중복 제거 등
  5. Optional 필드    — 초기화 순서 문제 해결
  6. 체크포인트        — MemorySaver로 상태 영속화
"""

import operator
from typing import Annotated, Optional, List
from typing_extensions import TypedDict


# ════════════════════════════════════════════════════════
# 보조 타입 정의
# ════════════════════════════════════════════════════════

class RetrievedDoc(TypedDict):
    """RAG / MCP 검색 결과 하나를 담는 단위 타입."""
    content: str
    source: str          # 파일명 또는 URL
    doc_type: str        # "python_basics" | "langchain" | "ai_concepts" | "web"
    rrf_score: float     # 관련도 점수 (0 ~ 1)
    tool: str            # "rag" | "confluence" | "web_search" | "pdf"


class PlanStep(TypedDict):
    """Plan 노드가 만든 서브 질문 하나."""
    query: str
    rationale: str       # 왜 이 서브 질문이 필요한지
    priority: int        # 1(높음) ~ 3(낮음)


# ════════════════════════════════════════════════════════
# 커스텀 Reducer 함수들
# ════════════════════════════════════════════════════════

def keep_best_score(current: Optional[float], new: Optional[float]) -> Optional[float]:
    """
    점수 필드용 Reducer — 두 값 중 더 높은 점수를 유지합니다.

    LangGraph Reducer 규칙:
      - 첫 번째 인자: 현재 State에 저장된 값
      - 두 번째 인자: 노드가 반환한 새 값
      - 반환값: 최종적으로 State에 저장될 값

    사용 예:
      score: Annotated[Optional[float], keep_best_score]

    None이 들어오면 None이 아닌 쪽을 유지합니다.
    """
    if current is None:
        return new
    if new is None:
        return current
    return max(current, new)


def merge_docs_deduplicated(
    current: List[RetrievedDoc],
    new: List[RetrievedDoc],
) -> List[RetrievedDoc]:
    """
    검색 결과 병합 Reducer — content 기준으로 중복 제거 후 rrf_score 내림차순 정렬.

    Retrieve 노드가 여러 번 호출될 때 (재검색, 멀티 쿼리) 중복 청크가
    쌓이지 않도록 막아줍니다.
    """
    seen: set = set()
    merged: List[RetrievedDoc] = []

    for doc in current + new:
        key = doc["content"][:100]   # 앞 100자로 중복 판별
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    # 관련도 높은 순 정렬
    merged.sort(key=lambda d: d.get("rrf_score", 0.0), reverse=True)
    return merged


def update_skill_doc(current: str, new: str) -> str:
    """
    스킬 문서 Reducer — 빈 문자열로 덮어쓰는 실수를 방지합니다.

    SkillOpt가 개선된 스킬 문서를 반환할 때만 업데이트됩니다.
    """
    if not new or not new.strip():
        return current    # 빈 문자열이면 현재 값 유지
    return new


# ════════════════════════════════════════════════════════
# AgentState 정의
# ════════════════════════════════════════════════════════

class AgentState(TypedDict):
    """
    멀티소스 지식 탐색 에이전트의 공유 상태.

    ┌─────────────────────────────────────────────────────┐
    │  [필드 그룹 1] 입력 — Plan 노드가 채움              │
    ├─────────────────────────────────────────────────────┤
    │  [필드 그룹 2] 검색 결과 — Retrieve 노드가 채움     │
    ├─────────────────────────────────────────────────────┤
    │  [필드 그룹 3] 출력 — Answer 노드가 채움            │
    ├─────────────────────────────────────────────────────┤
    │  [필드 그룹 4] 피드백 — SkillOpt 노드가 채움        │
    └─────────────────────────────────────────────────────┘

    ── Reducer 빠른 참조 ──────────────────────────────────
    필드 타입              병합 방식         사용 노드
    ──────────────────────────────────────────────────────
    str, float, bool      last-write-wins   어느 노드든 덮어씀
    Annotated[list, add]  누적 (append)     messages
    Annotated[..., fn]    커스텀 함수       score, rag_results
    ──────────────────────────────────────────────────────
    """

    # ── [그룹 1] 입력 필드 ────────────────────────────────

    query: str
    """사용자가 입력한 원본 질문. 절대 수정하지 않는 불변 필드."""

    sub_queries: List[PlanStep]
    """
    Plan 노드가 분해한 서브 질문 목록.
    Reducer 미지정 → last-write-wins.
    Plan을 재실행하면 이전 sub_queries는 완전히 덮어씌워집니다.
    """

    # ── [그룹 2] 검색 결과 필드 ───────────────────────────

    rag_results: Annotated[List[RetrievedDoc], merge_docs_deduplicated]
    """
    RAG + MCP 검색 결과.

    Reducer: merge_docs_deduplicated
    → Retrieve 노드가 여러 번 실행되어도 중복 없이 누적됩니다.
    → rrf_score 내림차순 정렬이 자동 유지됩니다.

    초기값: []  (test_state.py에서 StateGraph.compile() 시 주입)
    """

    mcp_tool_calls: Annotated[List[dict], operator.add]
    """
    MCP 툴 호출 기록 (디버깅/감사용).
    operator.add → 리스트 누적 append.
    예: [{"tool": "confluence", "query": "...", "result_count": 3}, ...]
    """

    # ── [그룹 3] 출력 필드 ────────────────────────────────

    context: str
    """
    Reason 노드가 검색 결과를 정제하여 만든 컨텍스트 문자열.
    LLM 프롬프트에 직접 삽입됩니다.
    """

    answer: str
    """Answer 노드가 생성한 최종 답변."""

    messages: Annotated[List[dict], operator.add]
    """
    전체 대화 이력.

    Reducer: operator.add (리스트 누적)
    → 매 노드 실행마다 새 메시지가 append됩니다.
    → 체크포인트 복원 시 전체 대화 흐름을 재현합니다.

    형식:
        {"role": "user",      "content": "질문"}
        {"role": "assistant", "content": "답변",  "node": "answer"}
        {"role": "tool",      "content": "...",   "node": "retrieve", "tool": "rag"}
    """

    # ── [그룹 4] SkillOpt 피드백 필드 ─────────────────────

    skill_doc: Annotated[str, update_skill_doc]
    """
    SkillOpt이 관리하는 탐색 전략 문서 (자연어).
    Plan 노드가 프롬프트에 포함시켜 탐색 품질을 개선합니다.

    Reducer: update_skill_doc
    → 빈 문자열로 실수로 덮어쓰는 것을 방지합니다.
    """

    score: Annotated[Optional[float], keep_best_score]
    """
    답변 품질 점수 (0.0 ~ 1.0).
    SkillOpt 노드가 평가하고 기록합니다.

    Reducer: keep_best_score
    → 재시도 시 더 높은 점수만 유지합니다.
    """

    # ── [그룹 5] 메타 / 제어 필드 ─────────────────────────

    retry_count: int
    """
    낮은 점수로 인한 재시도 횟수. 무한 루프 방지용.
    조건부 엣지에서 이 값으로 Answer → Plan 재시도 여부를 결정합니다.
    """

    error: Optional[str]
    """
    노드 실행 중 발생한 에러 메시지.
    None이면 정상, 값이 있으면 에러 처리 노드로 라우팅합니다.
    """


# ════════════════════════════════════════════════════════
# [참고] TypedDict vs Pydantic 선택 근거
# ════════════════════════════════════════════════════════

"""
LangGraph에서 TypedDict를 권장하는 이유:

1. LangGraph 내부 직렬화 호환성
   - LangGraph는 State를 JSON으로 직렬화해 체크포인트에 저장합니다.
   - Pydantic 모델은 JSON 변환 시 validator가 재실행되어
     Annotated reducer와 충돌할 수 있습니다.

2. Reducer 우선 처리
   - Annotated[list, operator.add] 같은 reducer 메타데이터를
     TypedDict는 그대로 보존합니다.
   - Pydantic은 Field()로 감싸야 하며 직렬화 시 메타가 소실됩니다.

3. 성능
   - TypedDict는 dict의 얇은 래퍼라 인스턴스 생성 오버헤드가 없습니다.
   - 노드가 매 실행마다 State 딕셔너리를 복사하는 LangGraph 구조에 적합합니다.

[Pydantic이 필요한 경우]
- 노드 내부에서 입력값을 엄격히 검증해야 할 때
- FastAPI 엔드포인트로 State를 직접 노출할 때
→ 이 경우 AgentState는 TypedDict로 유지하되,
  각 노드 함수 내부에서 Pydantic 모델로 변환 후 검증합니다.

  def plan_node(state: AgentState) -> dict:
      validated = PlanInput(**state)   # ← 노드 내부에서만 Pydantic 사용
      ...
"""


# ════════════════════════════════════════════════════════
# 초기 State 팩토리
# ════════════════════════════════════════════════════════

def make_initial_state(
    query: str,
    skill_doc: str = "",
) -> dict:
    """
    AgentState의 초기값을 생성하는 팩토리 함수.

    LangGraph는 StateGraph.invoke() 호출 시
    제공된 dict를 AgentState와 병합합니다.
    명시하지 않은 필드는 TypedDict 기본값(없음)으로 남아
    첫 접근 시 KeyError가 발생할 수 있으므로
    모든 필드를 여기서 명시적으로 초기화합니다.

    Args:
        query: 사용자 질문
        skill_doc: SkillOpt 스킬 문서 (없으면 기본 전략 사용)

    Returns:
        AgentState와 호환되는 초기 dict
    """
    default_skill = (
        "## 학습 튜터 전략 v1\n"
        "- 질문을 2~3개의 구체적인 서브 질문으로 분해하세요.\n"
        "- Python 문법·자료구조 질문은 doc_type='python_basics' 필터를 사용하세요.\n"
        "- LangChain·LangGraph 질문은 doc_type='langchain' 필터를 사용하세요.\n"
        "- RAG·임베딩·벡터 검색 질문은 doc_type='ai_concepts' 필터를 사용하세요.\n"
        "- 정보가 불충분하면 web_search 툴을 추가로 호출하세요.\n"
    )

    return {
        # 그룹 1: 입력
        "query": query,
        "sub_queries": [],

        # 그룹 2: 검색 결과
        "rag_results": [],
        "mcp_tool_calls": [],

        # 그룹 3: 출력
        "context": "",
        "answer": "",
        "messages": [{"role": "user", "content": query}],

        # 그룹 4: SkillOpt
        "skill_doc": skill_doc or default_skill,
        "score": None,

        # 그룹 5: 메타
        "retry_count": 0,
        "error": None,
    }


# ════════════════════════════════════════════════════════
# [심화] 체크포인트 설정
# ════════════════════════════════════════════════════════

def build_checkpointed_graph(graph_builder):
    """
    MemorySaver를 연결해 State를 대화 세션 간에 유지합니다.

    체크포인트의 두 가지 용도:
      1. 멀티턴 대화: thread_id가 같으면 이전 State에서 이어서 실행
      2. 장애 복구:   노드 실행 중 에러 → 마지막 체크포인트부터 재실행

    사용 예:
        graph = build_checkpointed_graph(graph_builder)

        # 첫 번째 질문
        result1 = graph.invoke(
            make_initial_state("휴가 정책 알려줘"),
            config={"configurable": {"thread_id": "session-001"}}
        )

        # 같은 thread_id → 이전 messages가 유지된 채로 이어서 실행
        result2 = graph.invoke(
            {"query": "재택근무는 어떻게 돼?"},
            config={"configurable": {"thread_id": "session-001"}}
        )
        # result2의 messages에는 첫 대화 내용도 포함됩니다.

    영속 저장이 필요하면 MemorySaver → SqliteSaver로 교체:
        from langgraph.checkpoint.sqlite import SqliteSaver
        checkpointer = SqliteSaver.from_conn_string("./checkpoints.db")
    """
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    return graph_builder.compile(checkpointer=checkpointer)
