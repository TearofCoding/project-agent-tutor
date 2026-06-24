"""
main.py
───────
Enterprise Doc Agent 전체 파이프라인 실행 진입점.

1단계 RAG + 2단계 AgentState + 3단계 MCP + 4단계 LangGraph + 5단계 SkillOpt
가 모두 이 파일 하나에서 조립되어 동작합니다.

[실행 방법]

  # 기본 대화형 모드
  python main.py

  # 단일 질문 모드
  python main.py --query "연차 휴가 신청 방법이 어떻게 되나요?"

  # 스킬 문서 진화 이력 출력
  python main.py --history

  # 벡터 DB 재구축
  python main.py --reindex

  # 비상호작용 데모 (5개 샘플 질문 자동 실행)
  python main.py --demo

[환경 변수 (선택)]
  ANTHROPIC_API_KEY      실제 Claude API 사용 시 설정
  CONFLUENCE_URL         Confluence 연동 시
  CONFLUENCE_EMAIL       Confluence 연동 시
  CONFLUENCE_API_TOKEN   Confluence 연동 시
"""

import argparse
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

load_dotenv(os.path.join(ROOT, ".env"))


# ════════════════════════════════════════════════════════
# 설정
# ════════════════════════════════════════════════════════

DATA_DIR      = os.path.join(ROOT, "data", "sample_docs")
SKILL_DOC_PATH = os.path.join(ROOT, "skill_doc.md")

DEMO_QUERIES = [
    "Python 리스트와 튜플의 차이점은 무엇인가요?",
    "LangGraph에서 State와 노드는 어떻게 연결되나요?",
    "RAG 시스템에서 청킹 크기는 어떻게 결정해야 하나요?",
    "Python 클래스에서 __init__과 __str__ 메서드의 역할은 무엇인가요?",
    "Dense 검색과 BM25 검색을 함께 쓰는 이유가 무엇인가요?",
]


# ════════════════════════════════════════════════════════
# 초기화
# ════════════════════════════════════════════════════════

def build_llm():
    """
    ANTHROPIC_API_KEY가 있으면 실제 Claude, 없으면 MockLLM을 반환합니다.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        try:
            from langchain_anthropic import ChatAnthropic
            llm = ChatAnthropic(model="claude-sonnet-4-6", api_key=api_key)
            print("  LLM: Claude claude-sonnet-4-6 (실제 API)")
            return llm
        except ImportError:
            print("  경고: langchain-anthropic 미설치. pip install langchain-anthropic")
    from agent.nodes import MockLLM
    print("  LLM: MockLLM (테스트 모드 — ANTHROPIC_API_KEY 미설정)")
    return MockLLM()


def setup(verbose: bool = True) -> tuple:
    """
    전체 파이프라인을 초기화하고 (graph, optimizer, skill_doc)을 반환합니다.

    순서:
      1. LLM 준비 (실제 API or Mock)
      2. RAG 벡터스토어 구축 (data/sample_docs/)
      3. skill_doc.md 로드
      4. LangGraph 그래프 컴파일
      5. SkillOptimizer 초기화
    """
    if verbose:
        print("\n" + "═" * 58)
        print("  Enterprise Doc Agent — 초기화")
        print("═" * 58)

    # 1. LLM
    llm = build_llm()

    # 2. RAG (nodes.py의 retrieve_node가 매번 호출하므로 여기선 연결 확인만)
    if verbose:
        print(f"  RAG 데이터: {DATA_DIR}")
        doc_count = len(list(Path(DATA_DIR).glob("*.*")))
        print(f"  문서 수: {doc_count}개")

    # 3. skill_doc
    if Path(SKILL_DOC_PATH).exists():
        skill_doc = Path(SKILL_DOC_PATH).read_text(encoding="utf-8")
        if verbose:
            print(f"  skill_doc: {SKILL_DOC_PATH} ({len(skill_doc)}자)")
    else:
        skill_doc = _default_skill_doc()
        Path(SKILL_DOC_PATH).write_text(skill_doc, encoding="utf-8")
        if verbose:
            print(f"  skill_doc: 기본 템플릿 생성 → {SKILL_DOC_PATH}")

    # 4. Graph
    from agent.nodes import set_llm
    from agent.graph import build_graph
    set_llm(llm)
    graph = build_graph(checkpointed=True)
    if verbose:
        print(f"  그래프: Plan→Retrieve→Reason→Answer→SkillOpt (체크포인트 활성화)")

    # 5. SkillOptimizer
    from agent.skillopt import SkillOptimizer
    optimizer = SkillOptimizer(llm=llm, base_dir=ROOT)
    if verbose:
        summary = optimizer.get_summary()
        ver = summary.get("current_version", optimizer.store.current_version())
        print(f"  SkillOpt: {summary['cycles']}사이클 이력 | "
              f"v{ver} | "
              f"평균점수 {summary['avg_score']:.3f}")
        print("═" * 58 + "\n")

    return graph, optimizer, skill_doc


# ════════════════════════════════════════════════════════
# 단일 질문 실행
# ════════════════════════════════════════════════════════

def ask(
    query:     str,
    graph,
    optimizer,
    skill_doc: str,
    thread_id: str = "default",
    verbose:   bool = True,
) -> dict:
    """
    질문 하나를 처리하고 결과를 반환합니다.

    1. LangGraph 그래프 실행 (Plan→Retrieve→Reason→Answer→SkillOpt)
    2. SkillOptimizer로 skill_doc 자동 개선 시도
    3. 개선된 skill_doc을 다음 질문에 반영
    """
    from agent.state import make_initial_state

    if verbose:
        print(f"\n{'─' * 58}")
        print(f"  질문: {query}")
        print('─' * 58)

    start = time.perf_counter()

    # ── 그래프 실행 ───────────────────────────────────
    initial = make_initial_state(query, skill_doc=skill_doc)
    config  = {"configurable": {"thread_id": thread_id}}

    try:
        result = graph.invoke(initial, config=config)
    except Exception as e:
        print(f"  [오류] 그래프 실행 실패: {e}")
        return {"answer": f"오류: {e}", "score": 0.0, "skill_doc": skill_doc}

    elapsed = time.perf_counter() - start

    # ── SkillOpt 사이클 ───────────────────────────────
    opt_result = optimizer.run_cycle(
        query   = query,
        answer  = result.get("answer", ""),
        context = result.get("context", ""),
    )

    new_skill_doc = opt_result["new_skill_doc"]

    # ── 출력 ─────────────────────────────────────────
    if verbose:
        answer = result.get("answer", "(답변 없음)")
        score  = result.get("score",  0.0) or opt_result["score"]

        print(f"\n  {answer}\n")
        print(f"  ┌─ 메타 정보 {'─' * 38}┐")
        print(f"  │ 점수:      {score:.2f}  {'✅ 통과' if score >= 0.7 else '↻ 개선 예정':<12}│")
        print(f"  │ 소요 시간: {elapsed:.2f}초                           │")
        print(f"  │ RAG 문서:  {len(result.get('rag_results', []))}개                              │")
        print(f"  │ MCP 호출:  {len(result.get('mcp_tool_calls', []))}회                              │")
        if opt_result.get("accepted"):
            op = opt_result["edit"].operation if opt_result["edit"] else "?"
            print(f"  │ SkillOpt:  [{op}] skill_doc v{opt_result['doc_version']} 업데이트  │")
        else:
            print(f"  │ SkillOpt:  변경 없음 (score OK or delta 미달)   │")
        print(f"  └{'─' * 50}┘")

    return {
        "answer":    result.get("answer", ""),
        "score":     opt_result["score"],
        "skill_doc": new_skill_doc,
        "elapsed":   elapsed,
        "accepted":  opt_result.get("accepted", False),
    }


# ════════════════════════════════════════════════════════
# 실행 모드들
# ════════════════════════════════════════════════════════

def run_interactive(graph, optimizer, skill_doc: str):
    """
    대화형 REPL 모드.
    Ctrl+C 또는 'exit' / 'quit' 입력 시 종료합니다.
    """
    print("\n대화형 모드 시작 ('exit' 입력 시 종료, '/history' 이력, '/skill' 현재 스킬 문서)\n")
    thread_id = f"session-{int(time.time())}"

    while True:
        try:
            raw = input("질문> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n종료합니다.")
            break

        if not raw:
            continue

        # 내부 커맨드
        if raw.lower() in ("exit", "quit", "q"):
            print("종료합니다.")
            break
        if raw == "/history":
            _print_history(optimizer)
            continue
        if raw == "/skill":
            print("\n[현재 skill_doc.md]")
            print(skill_doc)
            print()
            continue
        if raw == "/summary":
            _print_summary(optimizer)
            continue

        result = ask(raw, graph, optimizer, skill_doc, thread_id=thread_id)
        skill_doc = result["skill_doc"]  # 개선된 스킬 문서를 다음 질문에 반영


def run_single_query(query: str, graph, optimizer, skill_doc: str):
    """--query 플래그로 단일 질문을 처리합니다."""
    ask(query, graph, optimizer, skill_doc)


def run_demo(graph, optimizer, skill_doc: str):
    """--demo 플래그로 5개 샘플 질문을 순차 실행합니다."""
    print("\n데모 모드: 샘플 질문 5개를 자동으로 실행합니다.\n")
    total_scores = []

    for i, query in enumerate(DEMO_QUERIES, 1):
        print(f"\n[{i}/{len(DEMO_QUERIES)}]")
        result = ask(query, graph, optimizer, skill_doc)
        skill_doc = result["skill_doc"]
        total_scores.append(result["score"])

    # 데모 최종 요약
    print(f"\n{'═' * 58}")
    print("  데모 실행 완료")
    print(f"  평균 점수:  {sum(total_scores) / len(total_scores):.3f}")
    print(f"  최고 점수:  {max(total_scores):.3f}")
    print(f"  최저 점수:  {min(total_scores):.3f}")
    print('═' * 58)
    _print_summary(optimizer)


def run_reindex():
    """--reindex 플래그로 RAG 벡터 DB를 재구축합니다."""
    from rag.ingest import build_vectorstore
    print(f"\nRAG 벡터 DB 재구축: {DATA_DIR}")
    vectorstore = build_vectorstore(DATA_DIR)
    stats = vectorstore.get_stats()
    print(f"\n재구축 완료: {stats['total_chunks']}개 청크 | {stats['doc_types']}")


def run_history(optimizer):
    """--history 플래그로 SkillOpt 진화 이력을 출력합니다."""
    optimizer.print_evolution()


# ════════════════════════════════════════════════════════
# 출력 유틸리티
# ════════════════════════════════════════════════════════

def _print_history(optimizer):
    optimizer.print_evolution()


def _print_summary(optimizer):
    summary = optimizer.get_summary()
    print(f"\n  SkillOpt 요약:")
    print(f"    총 사이클:    {summary['cycles']}")
    print(f"    편집 수락:    {summary['accepted']}건 ({summary['acceptance_rate']:.0%})")
    print(f"    평균 점수:    {summary['avg_score']:.3f}")
    trend = summary["score_trend"]
    arrow = "↑" if trend["improved"] else "→"
    print(f"    점수 추세:    {trend['early_avg']:.3f} {arrow} {trend['late_avg']:.3f}")
    print(f"    스킬 버전:    v{summary.get('current_version', '?')}")
    if summary.get("edit_ops"):
        print(f"    편집 분포:    {summary['edit_ops']}")


def _default_skill_doc() -> str:
    return """\
# 탐색 전략 문서 (v1)

## 핵심 원칙

- 질문을 **2~3개의 독립적인 서브 질문**으로 분해하세요.
- 검색 결과에 반드시 **출처 파일명**을 포함하세요.
- 검색이 부족하면 **web_search 툴**을 보완적으로 사용하세요.

## 문서 타입별 필터

| 질문 유형                        | doc_type 필터   |
|----------------------------------|----------------|
| 파이썬 문법·자료구조·함수·클래스  | python_basics   |
| LangChain·LangGraph·에이전트     | langchain       |
| RAG·임베딩·벡터 검색·청킹        | ai_concepts     |
"""


# ════════════════════════════════════════════════════════
# 진입점
# ════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Enterprise Doc Agent — 기업 내부 문서 탐색 AI 에이전트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
예시:
  python main.py                              # 대화형 모드
  python main.py --query "연차 정책 알려줘"   # 단일 질문
  python main.py --demo                       # 5개 샘플 자동 실행
  python main.py --history                    # SkillOpt 진화 이력
  python main.py --reindex                    # RAG 벡터 DB 재구축
        """,
    )
    parser.add_argument("--query",   type=str, help="단일 질문 실행")
    parser.add_argument("--demo",    action="store_true", help="데모 모드 (5개 샘플 질문)")
    parser.add_argument("--history", action="store_true", help="SkillOpt 진화 이력 출력")
    parser.add_argument("--reindex", action="store_true", help="RAG 벡터 DB 재구축")
    parser.add_argument("--quiet",   action="store_true", help="초기화 메시지 숨김")
    args = parser.parse_args()

    # --reindex는 graph 없이 단독 실행
    if args.reindex:
        run_reindex()
        return

    # 나머지 모드: 전체 파이프라인 초기화
    graph, optimizer, skill_doc = setup(verbose=not args.quiet)

    if args.history:
        run_history(optimizer)
    elif args.query:
        run_single_query(args.query, graph, optimizer, skill_doc)
    elif args.demo:
        run_demo(graph, optimizer, skill_doc)
    else:
        run_interactive(graph, optimizer, skill_doc)


if __name__ == "__main__":
    main()
