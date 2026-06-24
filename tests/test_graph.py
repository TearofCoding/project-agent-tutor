"""
tests/test_graph.py
───────────────────
LangGraph 전체 그래프 통합 테스트.

python tests/test_graph.py 로 실행.

테스트 항목:
  1.  그래프 구조 확인 (노드, 엣지)
  2.  plan_node 단독 실행 및 State 업데이트 검증
  3.  retrieve_node — RAG + MCP 병렬 검색
  4.  reason_node — 컨텍스트 정제
  5.  answer_node — 최종 답변 생성
  6.  skillopt_node — 점수 평가 + skill_doc 개선
  7.  should_continue — 조건부 엣지 라우팅
  8.  E2E: 단일 질문 전체 실행 (pass 경로)
  9.  E2E: 재시도 루프 (retry → pass)
  10. 멀티턴 세션 — 같은 thread_id로 대화 이어받기
  11. 실제 프로덕션 LLM 교체 가이드 출력
"""

import sys
import os
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent.state  import AgentState, PlanStep, RetrievedDoc, make_initial_state
from agent.nodes  import (
    plan_node, retrieve_node, reason_node, answer_node, skillopt_node,
    should_continue, set_llm, MockLLM,
)
from agent.graph  import build_graph, run_query, run_session, print_graph_structure


def sep(title: str):
    print(f"\n{'─' * 58}")
    print(f"  {title}")
    print('─' * 58)


# 모든 테스트에서 MockLLM 사용 (API 키 불필요)
set_llm(MockLLM())


# ════════════════════════════════════════════════════════
# 테스트 1: 그래프 구조 확인
# ════════════════════════════════════════════════════════

sep("테스트 1: 그래프 구조 확인")

graph = build_graph()
nodes = list(graph.nodes)
print(f"  등록된 노드: {nodes}")

expected_nodes = ["plan", "retrieve", "reason", "answer", "skillopt"]
for n in expected_nodes:
    assert n in nodes, f"노드 누락: {n}"

print_graph_structure()
print("✅ 그래프 구조 확인")


# ════════════════════════════════════════════════════════
# 테스트 2: plan_node 단독 실행
# ════════════════════════════════════════════════════════

sep("테스트 2: plan_node — query → sub_queries")

state = make_initial_state("연차 휴가 신청 방법이 어떻게 되나요?")
update = plan_node(state)

print(f"  반환 필드: {list(update.keys())}")
print(f"  sub_queries: {len(update['sub_queries'])}개")
for sq in update['sub_queries']:
    print(f"    [{sq['priority']}] {sq['query']} — {sq['rationale']}")
print(f"  messages: {update['messages'][0]['content']}")

assert "sub_queries" in update
assert "messages"    in update
assert len(update["sub_queries"]) >= 1
assert all(isinstance(sq, dict) for sq in update["sub_queries"])
# LangGraph 핵심: 반환하지 않은 필드는 update에 없어야 함
assert "rag_results" not in update, "plan은 rag_results를 반환하면 안 됩니다"
print("✅ plan_node 확인")


# ════════════════════════════════════════════════════════
# 테스트 3: retrieve_node — 병렬 검색
# ════════════════════════════════════════════════════════

sep("테스트 3: retrieve_node — RAG + MCP 병렬 검색")

state_with_plan = {
    **make_initial_state("재택근무 정책"),
    **update,  # plan 결과 병합
}
retrieve_update = retrieve_node(state_with_plan)

print(f"  RAG + MCP 결과: {len(retrieve_update['rag_results'])}개 문서")
print(f"  MCP 툴 호출 기록: {len(retrieve_update['mcp_tool_calls'])}회")
for log in retrieve_update['mcp_tool_calls']:
    print(f"    [{log['tool']}] '{log['query']}' → {log['count']}개")

assert "rag_results"    in retrieve_update
assert "mcp_tool_calls" in retrieve_update
# 반환하지 않은 필드 검사
assert "answer"     not in retrieve_update
assert "sub_queries" not in retrieve_update
print("✅ retrieve_node 확인")


# ════════════════════════════════════════════════════════
# 테스트 4: reason_node — 컨텍스트 정제
# ════════════════════════════════════════════════════════

sep("테스트 4: reason_node — rag_results → context")

state_with_retrieval = {
    **state_with_plan,
    **retrieve_update,
}
reason_update = reason_node(state_with_retrieval)

print(f"  context 생성됨: {len(reason_update['context'])}자")
print(f"  미리보기: {reason_update['context'][:100]}...")

assert "context"  in reason_update
assert len(reason_update["context"]) > 0
assert "rag_results" not in reason_update
print("✅ reason_node 확인")


# ════════════════════════════════════════════════════════
# 테스트 5: answer_node — 최종 답변
# ════════════════════════════════════════════════════════

sep("테스트 5: answer_node — context → 최종 답변")

state_with_context = {**state_with_retrieval, **reason_update}
answer_update = answer_node(state_with_context)

print(f"  answer 생성됨: {len(answer_update['answer'])}자")
print(f"  미리보기: {answer_update['answer'][:120]}...")

assert "answer"   in answer_update
assert "messages" in answer_update
assert len(answer_update["answer"]) > 0
print("✅ answer_node 확인")


# ════════════════════════════════════════════════════════
# 테스트 6: skillopt_node — 평가 + 개선
# ════════════════════════════════════════════════════════

sep("테스트 6: skillopt_node — score 평가 + skill_doc 개선")

state_pre_skillopt = {**state_with_context, **answer_update}
skillopt_update = skillopt_node(state_pre_skillopt)

print(f"  score: {skillopt_update['score']:.2f}")
print(f"  retry_count: {skillopt_update['retry_count']}")
original_len = len(state_pre_skillopt.get("skill_doc", ""))
new_len      = len(skillopt_update.get("skill_doc", ""))
print(f"  skill_doc: {original_len}자 → {new_len}자 (변화: {new_len - original_len:+d}자)")

assert "score"       in skillopt_update
assert "retry_count" in skillopt_update
assert 0.0 <= skillopt_update["score"] <= 1.0
print("✅ skillopt_node 확인")


# ════════════════════════════════════════════════════════
# 테스트 7: should_continue — 조건부 엣지 라우팅
# ════════════════════════════════════════════════════════

sep("테스트 7: should_continue — 라우팅 로직 검증")

cases = [
    ({"score": None,  "retry_count": 0}, "retry", "점수 없음, 첫 시도"),
    ({"score": 0.50,  "retry_count": 0}, "retry", "점수 미달, 재시도 가능"),
    ({"score": 0.50,  "retry_count": 1}, "retry", "점수 미달, 1회차"),
    ({"score": 0.50,  "retry_count": 2}, "pass",  "최대 재시도 초과 → 강제 종료"),
    ({"score": 0.75,  "retry_count": 0}, "pass",  "점수 통과"),
    ({"score": 0.70,  "retry_count": 0}, "pass",  "점수 경계값 정확히 0.7"),
]

for partial, expected, desc in cases:
    full = {**make_initial_state("test"), **partial}
    route = should_continue(full)
    assert route == expected, f"라우팅 실패: {desc} → '{route}' (기대: '{expected}')"
    icon = "✓" if route == "pass" else "↻"
    print(f"  [{icon}] score={partial['score']}, retry={partial['retry_count']} → '{route}' ({desc})")

print("✅ should_continue 라우팅 확인")


# ════════════════════════════════════════════════════════
# 테스트 8: E2E — 단일 질문 전체 실행 (pass 경로)
# ════════════════════════════════════════════════════════

sep("테스트 8: E2E — 단일 질문 전체 실행")

result = run_query(
    query="우리 회사 온보딩 첫날 해야 할 일이 뭔가요?",
    verbose=True,
)

assert result.get("answer"),       "answer가 비어 있습니다"
assert result.get("score"),        "score가 없습니다"
assert len(result["messages"]) >= 4, \
    f"messages 부족: {len(result['messages'])}개"

# messages 흐름 검증: user → plan → retrieve → reason → answer → skillopt
node_sequence = [m.get("node", "user") for m in result["messages"]]
print(f"\n  messages 흐름: {node_sequence}")
assert "plan"     in node_sequence
assert "retrieve" in node_sequence
assert "answer"   in node_sequence
assert "skillopt" in node_sequence
print("✅ E2E 단일 질문 실행 확인")


# ════════════════════════════════════════════════════════
# 테스트 9: E2E — 재시도 루프 강제 유도
# ════════════════════════════════════════════════════════

sep("테스트 9: E2E — 재시도 루프 (낮은 score MockLLM)")

class LowScoreMock(MockLLM):
    """항상 0.3점을 반환해 재시도를 강제하는 MockLLM."""
    def invoke(self, prompt: str) -> str:
        if "점수" in prompt or "score" in prompt or "평가" in prompt:
            return json.dumps({"score": 0.3, "reason": "낮은 품질"})
        return super().invoke(prompt)

set_llm(LowScoreMock())
graph_retry = build_graph()

initial_state = make_initial_state("재택근무 규정")
result_retry  = graph_retry.invoke(initial_state)

print(f"  최종 score:       {result_retry.get('score'):.2f}")
print(f"  최종 retry_count: {result_retry.get('retry_count')}")

# retry_count = 2에서 강제 종료
assert result_retry.get("retry_count") == 2, \
    f"retry_count가 2여야 합니다: {result_retry.get('retry_count')}"

# plan이 여러 번 실행됐는지 확인 (messages에 plan 노드 기록 3개)
plan_msgs = [m for m in result_retry["messages"] if m.get("node") == "plan"]
print(f"  plan 실행 횟수: {len(plan_msgs)}회 (초기 1회 + retry 1회)")
assert len(plan_msgs) == 2, f"plan이 2회 실행돼야 합니다: {len(plan_msgs)}회"

# 다시 정상 MockLLM으로 복원
set_llm(MockLLM())
print("✅ 재시도 루프 (최대 2회) 확인")


# ════════════════════════════════════════════════════════
# 테스트 10: 멀티턴 세션 — thread_id로 대화 이어받기
# ════════════════════════════════════════════════════════

sep("테스트 10: 멀티턴 세션 — 체크포인트 대화 연속")

results = run_session(
    queries=[
        "연차 일수가 몇 일인가요?",
        "그럼 반차는 어떻게 신청하나요?",
    ],
    thread_id="test-session-42",
    verbose=True,
)

assert len(results) == 2

# 2턴의 총 messages 수 = 1턴 누적 + 2턴 추가
r1_count = len(results[0]["messages"])
r2_count = len(results[1]["messages"])
print(f"\n  1턴 messages: {r1_count}개")
print(f"  2턴 messages: {r2_count}개 (이전 {r1_count}개 + 새 {r2_count - r1_count}개)")
assert r2_count > r1_count, "2턴에서 messages가 누적되지 않았습니다"
print("✅ 멀티턴 세션 확인")


# ════════════════════════════════════════════════════════
# 최종 요약
# ════════════════════════════════════════════════════════

sep("✅ 전체 테스트 통과!")
print(f"""
LangGraph 핵심 패턴 요약:

  패턴                   코드                               효과
  ──────────────────────────────────────────────────────────
  고정 엣지              add_edge("a", "b")                 항상 a→b
  조건부 엣지            add_conditional_edges(fn, mapping) 동적 분기
  재시도 루프            "retry" → "plan"                   품질 개선
  체크포인트             compile(MemorySaver)               멀티턴 유지
  Human-in-the-loop     interrupt_before=["answer"]        사람 검토

  LLM 교체:
    from langchain_anthropic import ChatAnthropic
    from agent.nodes import set_llm
    set_llm(ChatAnthropic(model="claude-sonnet-4-6"))
    result = run_query("질문", verbose=True)

다음 단계:
  → 5단계: SkillOpt 피드백 루프 심화 (held-out validation 강화)
  → ANTHROPIC_API_KEY 설정 후 실제 LLM으로 교체
""")
