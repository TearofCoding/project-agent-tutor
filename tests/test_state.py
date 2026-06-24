"""
tests/test_state.py
───────────────────
AgentState의 모든 핵심 동작을 검증하는 테스트.

python tests/test_state.py 로 실행.

테스트 항목:
  1. 기본 State 초기화 및 필드 검증
  2. last-write-wins reducer (일반 필드)
  3. operator.add reducer (messages 누적)
  4. merge_docs_deduplicated reducer (중복 제거 + 정렬)
  5. keep_best_score reducer (점수 최댓값)
  6. update_skill_doc reducer (빈 문자열 방어)
  7. 실제 StateGraph에서 두 노드가 State를 주고받는 통합 테스트
  8. 체크포인트: thread_id로 대화 이어받기
  9. 조건부 엣지: score 기반 retry 라우팅
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.state import (
    AgentState, RetrievedDoc, PlanStep,
    keep_best_score, merge_docs_deduplicated, update_skill_doc,
    make_initial_state, build_checkpointed_graph,
)
from langgraph.graph import StateGraph, END


def sep(title: str):
    print(f"\n{'─' * 55}")
    print(f"  {title}")
    print('─' * 55)


# ════════════════════════════════════════════════════════
# 테스트 1: 초기 State 구조 검증
# ════════════════════════════════════════════════════════

sep("테스트 1: 초기 State 구조 검증")

state = make_initial_state("연차 휴가 신청 방법")

# 필수 필드 존재 확인
required = ["query", "sub_queries", "rag_results", "mcp_tool_calls",
            "context", "answer", "messages", "skill_doc",
            "score", "retry_count", "error"]
for field in required:
    assert field in state, f"필드 누락: {field}"

assert state["query"] == "연차 휴가 신청 방법"
assert state["messages"] == [{"role": "user", "content": "연차 휴가 신청 방법"}]
assert state["score"] is None
assert state["retry_count"] == 0
assert state["error"] is None
assert "탐색 전략" in state["skill_doc"]

print(f"  query        : {state['query']!r}")
print(f"  messages[0]  : {state['messages'][0]}")
print(f"  skill_doc    : {state['skill_doc'][:50]}...")
print("✅ 초기화 성공")


# ════════════════════════════════════════════════════════
# 테스트 2: last-write-wins (일반 필드)
# ════════════════════════════════════════════════════════

sep("테스트 2: last-write-wins (query, answer)")

# query는 Reducer가 없으므로 나중에 쓴 값이 완전히 덮어씁니다.
# 실제 그래프에서 Plan 노드가 sub_queries를 재생성할 때 이 방식으로 작동합니다.

state_a = {"query": "원래 질문", "answer": ""}
state_b = {"query": "새로운 질문"}   # answer 키가 없어도 OK

# LangGraph 내부 병합 시뮬레이션 (키가 있는 필드만 업데이트)
merged = {**state_a, **{k: v for k, v in state_b.items()}}
assert merged["query"] == "새로운 질문"
assert merged["answer"] == ""           # state_b에 없으면 state_a 값 유지

print(f"  before: query={state_a['query']!r}")
print(f"  after : query={merged['query']!r}")
print(f"  answer 유지: {merged['answer']!r}")
print("✅ last-write-wins 동작 확인")


# ════════════════════════════════════════════════════════
# 테스트 3: operator.add reducer (messages 누적)
# ════════════════════════════════════════════════════════

sep("테스트 3: operator.add reducer (messages 누적)")

import operator

existing = [{"role": "user", "content": "질문"}]
new_msg  = [{"role": "assistant", "content": "답변", "node": "answer"}]

# operator.add = 리스트 연결 (append가 아닌 +)
result = operator.add(existing, new_msg)

assert len(result) == 2
assert result[0]["role"] == "user"
assert result[1]["node"] == "answer"

print(f"  기존 messages: {len(existing)}개")
print(f"  추가 messages: {len(new_msg)}개")
print(f"  병합 후:       {len(result)}개")
print(f"  messages[1]:   {result[1]}")
print("✅ operator.add reducer 확인")


# ════════════════════════════════════════════════════════
# 테스트 4: merge_docs_deduplicated reducer
# ════════════════════════════════════════════════════════

sep("테스트 4: merge_docs_deduplicated (중복 제거 + 정렬)")

def make_doc(content: str, score: float, tool: str = "rag") -> RetrievedDoc:
    return RetrievedDoc(content=content, source="test.txt",
                        doc_type="hr_policy", rrf_score=score, tool=tool)

existing_docs = [
    make_doc("연차는 11일입니다", 0.85),
    make_doc("재택근무 주2회 허용", 0.70),
]
new_docs = [
    make_doc("연차는 11일입니다", 0.90),   # 중복 (content 동일)
    make_doc("병가 연 5일 유급",  0.95),   # 신규
]

merged_docs = merge_docs_deduplicated(existing_docs, new_docs)

assert len(merged_docs) == 3, f"중복 제거 실패: {len(merged_docs)}개"
assert merged_docs[0]["rrf_score"] == 0.95  # 가장 높은 score 먼저
assert merged_docs[1]["rrf_score"] == 0.85  # 중복 중 먼저 들어온 것 유지

print(f"  기존: {len(existing_docs)}개, 신규: {len(new_docs)}개 (중복 1개 포함)")
print(f"  병합 후: {len(merged_docs)}개 (중복 제거됨)")
for d in merged_docs:
    print(f"    [{d['rrf_score']:.2f}] {d['content']}")
print("✅ 중복 제거 + 정렬 확인")


# ════════════════════════════════════════════════════════
# 테스트 5: keep_best_score reducer
# ════════════════════════════════════════════════════════

sep("테스트 5: keep_best_score reducer")

# None 처리
assert keep_best_score(None, 0.75) == 0.75
assert keep_best_score(0.80, None) == 0.80

# 더 높은 값 유지
assert keep_best_score(0.65, 0.80) == 0.80   # 재시도 후 점수 향상
assert keep_best_score(0.90, 0.70) == 0.90   # 재시도 후 점수 하락 → 이전 유지

print(f"  None + 0.75  → {keep_best_score(None, 0.75)}")
print(f"  0.65 + 0.80  → {keep_best_score(0.65, 0.80)}  (향상)")
print(f"  0.90 + 0.70  → {keep_best_score(0.90, 0.70)}  (이전 유지)")
print("✅ keep_best_score 확인")


# ════════════════════════════════════════════════════════
# 테스트 6: update_skill_doc reducer
# ════════════════════════════════════════════════════════

sep("테스트 6: update_skill_doc (빈 문자열 방어)")

original = "## 탐색 전략 v1\n- HR 문서 우선 검색"

assert update_skill_doc(original, "")        == original   # 빈 문자열 무시
assert update_skill_doc(original, "   ")     == original   # 공백만도 무시
assert update_skill_doc(original, "## v2\n- 개선된 전략") == "## v2\n- 개선된 전략"

print(f"  빈 문자열 → 기존 유지: {update_skill_doc(original, '')[:30]}...")
print(f"  새 내용   → 교체됨:    {update_skill_doc(original, '## v2')}")
print("✅ update_skill_doc 확인")


# ════════════════════════════════════════════════════════
# 테스트 7: 실제 StateGraph 통합 테스트
# ════════════════════════════════════════════════════════

sep("테스트 7: StateGraph 통합 — 두 노드 State 전달")

def mock_plan_node(state: AgentState) -> dict:
    """Plan 노드: query를 읽어 sub_queries와 messages를 씀."""
    return {
        "sub_queries": [
            PlanStep(query="연차 일수는?",     rationale="핵심 정보", priority=1),
            PlanStep(query="반차 신청 방법은?", rationale="절차 정보", priority=2),
        ],
        "messages": [
            {"role": "assistant", "content": "질문을 2개로 분해했습니다.", "node": "plan"}
        ],
    }

def mock_retrieve_node(state: AgentState) -> dict:
    """Retrieve 노드: sub_queries를 읽어 rag_results와 messages를 씀."""
    docs = [
        RetrievedDoc(
            content="연차 입사 첫 해 11일",
            source="onboarding_guide.txt",
            doc_type="hr_policy",
            rrf_score=0.92,
            tool="rag",
        )
    ]
    return {
        "rag_results": docs,
        "mcp_tool_calls": [{"tool": "rag", "query": state["sub_queries"][0]["query"]}],
        "messages": [
            {"role": "tool", "content": f"{len(docs)}개 문서 검색됨", "node": "retrieve"}
        ],
    }

# 그래프 구성
builder = StateGraph(AgentState)
builder.add_node("plan",     mock_plan_node)
builder.add_node("retrieve", mock_retrieve_node)
builder.set_entry_point("plan")
builder.add_edge("plan", "retrieve")
builder.add_edge("retrieve", END)
graph = builder.compile()

# 실행
initial = make_initial_state("연차 휴가 신청 방법")
result  = graph.invoke(initial)

# 검증
assert len(result["sub_queries"]) == 2,          "sub_queries 생성 실패"
assert len(result["rag_results"]) == 1,           "rag_results 저장 실패"
assert len(result["mcp_tool_calls"]) == 1,        "mcp_tool_calls 저장 실패"
assert len(result["messages"]) == 3, \
    f"messages 누적 실패: {len(result['messages'])}개"
# user(1) + plan(1) + retrieve(1) = 3

print(f"  sub_queries: {len(result['sub_queries'])}개")
print(f"  rag_results: {len(result['rag_results'])}개")
print(f"  messages 누적: {len(result['messages'])}개 (user+plan+retrieve)")
for msg in result["messages"]:
    role = msg["role"]
    node = msg.get("node", "user")
    preview = msg["content"][:40]
    print(f"    [{node:8s}] {role}: {preview}")
print("✅ StateGraph 통합 테스트 통과")


# ════════════════════════════════════════════════════════
# 테스트 8: 체크포인트 — thread_id로 대화 이어받기
# ════════════════════════════════════════════════════════

sep("테스트 8: 체크포인트 — thread_id로 대화 이어받기")

checkpointed_graph = build_checkpointed_graph(builder)

cfg1 = {"configurable": {"thread_id": "session-abc"}}

# 첫 번째 턴
r1 = checkpointed_graph.invoke(make_initial_state("연차 정책 알려줘"), config=cfg1)
assert len(r1["messages"]) == 3

# 두 번째 턴 — 같은 thread_id로 이어서 실행
# messages Reducer(operator.add) 덕분에 이전 대화가 자동으로 누적됩니다.
r2 = checkpointed_graph.invoke(
    {"query": "재택근무는?", "sub_queries": [], "rag_results": [],
     "mcp_tool_calls": [], "context": "", "answer": "",
     "messages": [{"role": "user", "content": "재택근무는?"}],
     "skill_doc": r1["skill_doc"], "score": None, "retry_count": 0, "error": None},
    config=cfg1
)
# 두 번째 턴에서 messages는 이전 3개 + 현재 턴 3개 = 6개
assert len(r2["messages"]) == 6, \
    f"체크포인트 누적 실패: {len(r2['messages'])}개"

print(f"  1턴 messages: {len(r1['messages'])}개")
print(f"  2턴 messages: {len(r2['messages'])}개 (이전 대화 유지됨)")
print("✅ 체크포인트 대화 이어받기 확인")


# ════════════════════════════════════════════════════════
# 테스트 9: 조건부 엣지 — score 기반 retry 라우팅
# ════════════════════════════════════════════════════════

sep("테스트 9: 조건부 엣지 — score 기반 retry 라우팅")

def should_retry(state: AgentState) -> str:
    """
    Answer 노드 이후 라우팅 함수.

    score < 0.7  AND  retry_count < 2 → "plan" (재시도)
    score >= 0.7 OR   retry_count >= 2 → END

    LangGraph add_conditional_edges에서 사용:
        graph.add_conditional_edges("answer", should_retry,
                                    {"plan": "plan", "end": END})
    """
    score = state.get("score") or 0.0
    retries = state.get("retry_count", 0)

    if score < 0.7 and retries < 2:
        return "plan"    # 품질 미달 → Plan 노드로 재시도
    return "end"         # 통과 또는 최대 재시도 초과

# 케이스별 라우팅 검증
cases = [
    ({"score": None,  "retry_count": 0}, "plan", "점수 없음 → 재시도"),
    ({"score": 0.55,  "retry_count": 0}, "plan", "낮은 점수 → 재시도"),
    ({"score": 0.55,  "retry_count": 2}, "end",  "최대 재시도 초과 → 종료"),
    ({"score": 0.85,  "retry_count": 0}, "end",  "높은 점수 → 바로 종료"),
]

for state_partial, expected_route, desc in cases:
    full_state = {**make_initial_state("test"), **state_partial}
    route = should_retry(full_state)
    assert route == expected_route, f"라우팅 실패: {desc} → {route}"
    print(f"  score={state_partial['score']}, retry={state_partial['retry_count']} → '{route}' ({desc})")

print("✅ 조건부 엣지 라우팅 확인")


# ════════════════════════════════════════════════════════
# 최종 요약
# ════════════════════════════════════════════════════════

sep("✅ 전체 테스트 통과!")

print("""
AgentState 설계 핵심 요약:

  필드 종류       Reducer             언제 사용
  ─────────────────────────────────────────────────
  query           (없음, LWW)         덮어쓰기 필요한 단순 값
  messages        operator.add        대화 이력처럼 누적해야 할 리스트
  rag_results     merge_docs_deduplicated  중복 제거가 필요한 리스트
  score           keep_best_score     최솟값/최댓값만 유지할 숫자
  skill_doc       update_skill_doc    방어적 업데이트가 필요한 텍스트

다음 단계:
  → 3단계: MCP Server 구축 (mcp/server.py)
  → 4단계: LangGraph 노드 4개 연결 (agent/nodes.py + agent/graph.py)
""")
