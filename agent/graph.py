"""
agent/graph.py
──────────────
LangGraph 그래프 배선 완전 구현.

[핵심 API 3가지]
  add_edge(from, to)
    → 항상 이 방향으로 이동하는 고정 엣지

  add_conditional_edges(from, router_fn, mapping)
    → router_fn(state) 반환값으로 다음 노드를 결정하는 동적 엣지
    → mapping: {"반환값": "노드이름 또는 END"}

  set_entry_point(node)
    → START → 이 노드로 그래프 시작

[컴파일 옵션]
  compile()                         → 단순 실행
  compile(checkpointer=MemorySaver) → 멀티턴 + 장애 복구
  compile(interrupt_before=["plan"]) → 사람 개입(Human-in-the-loop)
"""

import sys
import os
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from langgraph.graph import StateGraph, END
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.state import AgentState, make_initial_state
from agent.nodes import (
    plan_node,
    retrieve_node,
    reason_node,
    answer_node,
    skillopt_node,
    should_continue,
    set_llm,
)


# ════════════════════════════════════════════════════════
# 그래프 빌더
# ════════════════════════════════════════════════════════

def build_graph(
    llm: Any = None,
    checkpointed: bool = False,
    interrupt_before: list[str] = None,
    db_path: str = "./checkpoints.db",
):
    """
    에이전트 그래프를 구성하고 컴파일합니다.

    Args:
        llm: LLM 인스턴스. None이면 MockLLM 사용.
             프로덕션: ChatAnthropic(model="claude-sonnet-4-6")

        checkpointed: True면 SqliteSaver 체크포인트 연결.
                      멀티턴 대화나 장애 복구가 필요할 때 사용.

        db_path: SQLite 체크포인트 파일 경로.

        interrupt_before: 해당 노드 실행 전에 그래프를 일시정지.
                          Human-in-the-loop 패턴에 사용.
                          예: ["answer"] → answer 전에 사람이 검토

    Returns:
        컴파일된 CompiledGraph 인스턴스

    [그래프 구조]
    START
      → plan        : query + skill_doc → sub_queries
      → retrieve    : RAG + MCP 병렬 → rag_results
      → reason      : rag_results → context
      → answer      : context → answer
      → skillopt    : score 평가 + skill_doc 개선
      → [조건부]
          pass  → END
          retry → plan  (최대 2회)
    """
    if llm is not None:
        set_llm(llm)

    # ── 그래프 정의 ───────────────────────────────────
    builder = StateGraph(AgentState)

    # 노드 등록
    builder.add_node("plan",     plan_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("reason",   reason_node)
    builder.add_node("answer",   answer_node)
    builder.add_node("skillopt", skillopt_node)

    # 진입점
    builder.set_entry_point("plan")

    # 고정 엣지 (순차 흐름)
    builder.add_edge("plan",     "retrieve")
    builder.add_edge("retrieve", "reason")
    builder.add_edge("reason",   "answer")
    builder.add_edge("answer",   "skillopt")

    # 조건부 엣지 (재시도 루프)
    builder.add_conditional_edges(
        "skillopt",
        should_continue,
        {
            "retry": "plan",   # score < 0.7, retry < 2 → Plan 재시작
            "pass":  END,      # score >= 0.7 or retry >= 2 → 종료
        },
    )

    # ── 컴파일 ───────────────────────────────────────
    compile_kwargs = {}

    if checkpointed:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        compile_kwargs["checkpointer"] = SqliteSaver(conn)

    if interrupt_before:
        compile_kwargs["interrupt_before"] = interrupt_before

    return builder.compile(**compile_kwargs)


# ════════════════════════════════════════════════════════
# 실행 헬퍼 함수들
# ════════════════════════════════════════════════════════

def run_query(
    query: str,
    skill_doc: str = "",
    llm: Any = None,
    verbose: bool = True,
) -> dict:
    """
    단일 질문을 실행하고 최종 State를 반환합니다.

    [단순 실행 — 체크포인트 없음]
    멀티턴이나 장애 복구가 필요 없는 단발성 질문에 사용합니다.

    Args:
        query:     사용자 질문
        skill_doc: SkillOpt 초기 스킬 문서 (없으면 기본값)
        llm:       LLM 인스턴스 (None이면 MockLLM)
        verbose:   노드 실행 로그 출력 여부

    Returns:
        최종 AgentState dict
    """
    graph   = build_graph(llm=llm)
    initial = make_initial_state(query, skill_doc=skill_doc)

    if verbose:
        print(f"\n{'═' * 55}")
        print(f"  질문: {query}")
        print(f"{'═' * 55}")

    result = graph.invoke(initial)

    if verbose:
        _print_run_summary(result)

    return result


def run_session(
    queries: list[str],
    thread_id: str = "default",
    llm: Any = None,
    verbose: bool = True,
) -> list[dict]:
    """
    여러 질문을 같은 세션(thread_id)으로 연속 실행합니다.

    [멀티턴 실행 — 체크포인트 사용]
    같은 thread_id로 이전 대화 컨텍스트가 유지됩니다.
    messages 필드에 모든 대화 이력이 누적됩니다.

    Args:
        queries:   연속 질문 리스트
        thread_id: 세션 ID (같은 ID = 같은 대화)
        llm:       LLM 인스턴스

    Returns:
        각 쿼리의 결과 State 리스트
    """
    graph   = build_graph(llm=llm, checkpointed=True)
    results = []
    config  = {"configurable": {"thread_id": thread_id}}

    for i, query in enumerate(queries, 1):
        if verbose:
            print(f"\n[턴 {i}/{len(queries)}] {query}")

        state = make_initial_state(query)
        # 이전 turn의 skill_doc 이어받기
        if results:
            state["skill_doc"] = results[-1].get("skill_doc", state["skill_doc"])

        result = graph.invoke(state, config=config)
        results.append(result)

        if verbose:
            print(f"  → 답변: {result.get('answer','')[:80]}...")
            print(f"  → score: {result.get('score', '?')}")

    return results


def run_with_human_review(
    query: str,
    llm: Any = None,
) -> dict:
    """
    answer 노드 직전에 사람이 검색 결과를 검토할 수 있는 패턴.

    [Human-in-the-loop 흐름]
    1. plan → retrieve → reason 실행
    2. interrupt_before=["answer"] 에서 일시정지
    3. 현재 State(context)를 사람이 검토
    4. graph.invoke()로 재개 또는 수정 후 재개

    실제 서비스에서 활용:
      - Slack 메시지로 담당자에게 검토 요청
      - 웹 UI에서 "수정 후 답변" 버튼 구현
    """
    graph   = build_graph(llm=llm, checkpointed=True,
                          interrupt_before=["answer"])
    config  = {"configurable": {"thread_id": f"review-{id(query)}"}}
    initial = make_initial_state(query)

    # 1단계: plan → retrieve → reason (answer 전에 중단)
    partial = graph.invoke(initial, config=config)

    print("\n[검토 필요] answer 노드 실행 전 context:")
    print(f"  context: {partial.get('context','')[:200]}...")
    print("\n  검색 결과를 확인 후 계속하려면 Enter를 누르세요...")
    input()   # 실제 서비스에서는 비동기 승인 API로 대체

    # 2단계: answer → skillopt 실행
    final = graph.invoke(None, config=config)
    return final


def _print_run_summary(state: dict):
    """실행 결과 요약을 출력합니다."""
    print(f"\n{'─' * 55}")
    print(f"  sub_queries: {len(state.get('sub_queries', []))}개")
    print(f"  rag_results: {len(state.get('rag_results', []))}개 문서")
    print(f"  mcp_calls:   {len(state.get('mcp_tool_calls', []))}회")
    print(f"  score:       {state.get('score', '?')}")
    print(f"  retry_count: {state.get('retry_count', 0)}")
    print(f"\n  [최종 답변]")
    answer = state.get("answer", "(없음)")
    # 너무 길면 자름
    if len(answer) > 300:
        print(f"  {answer[:300]}...")
    else:
        print(f"  {answer}")
    print(f"{'─' * 55}")


# ════════════════════════════════════════════════════════
# 그래프 시각화 (개발 도구)
# ════════════════════════════════════════════════════════

def print_graph_structure():
    """
    그래프의 노드와 엣지 구조를 텍스트로 출력합니다.
    LangGraph Studio 없이도 구조를 확인할 수 있습니다.
    """
    graph = build_graph()
    print("\n[그래프 노드]")
    for node in graph.nodes:
        print(f"  - {node}")

    print("\n[엣지 구조]")
    print("  START → plan")
    print("  plan  → retrieve")
    print("  retrieve → reason")
    print("  reason → answer")
    print("  answer → skillopt")
    print("  skillopt → [조건부]")
    print("             pass  → END")
    print("             retry → plan (최대 2회)")
