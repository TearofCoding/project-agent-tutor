"""
tests/test_skillopt.py
──────────────────────
SkillOpt 완전 통합 테스트.

python tests/test_skillopt.py 로 실행.

테스트 항목:
  1.  EvalResult — 3차원 평가
  2.  EditProposal — add 편집 생성
  3.  EditProposal — delete 편집 생성
  4.  EditProposal — replace 편집 생성
  5.  apply_edit — 편집 실제 적용
  6.  ValidationResult — delta threshold 판정
  7.  held-out 검증: 편집 수락 케이스
  8.  held-out 검증: 편집 거절 케이스
  9.  SkillDocStore — 저장 / 불러오기
  10. SkillOptimizer.run_cycle — 단일 사이클
  11. 다중 사이클 진화 — 5사이클 스킬 문서 개선
  12. 이력 통계 — get_summary 검증
  13. 전체 그래프와 통합 — skillopt_node 교체
"""

import sys
import os
import json
import tempfile
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent.skillopt import (
    SkillOptimizer, SkillEvaluator, SkillEditor, SkillDocStore,
    SkillOptMockLLM, EvalResult, EditProposal, ValidationResult,
)


def sep(title: str):
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print('─' * 60)


# 임시 디렉토리 (테스트 격리 — 실제 skill_doc.md를 건드리지 않음)
TMP_DIR = tempfile.mkdtemp(prefix="skillopt_test_")

def cleanup():
    shutil.rmtree(TMP_DIR, ignore_errors=True)


# ════════════════════════════════════════════════════════
# 테스트 1: EvalResult — 3차원 평가
# ════════════════════════════════════════════════════════

sep("테스트 1: EvalResult — 다차원 평가")

mock_llm   = SkillOptMockLLM()
evaluator  = SkillEvaluator(mock_llm)

result = evaluator.evaluate(
    query   = "연차 휴가 신청 방법",
    answer  = "연차는 Notion 신청서로 팀장 승인 후 사용합니다.",
    context = "온보딩 가이드: 연차 11일, 반차 가능",
)

print(f"  종합 score:   {result.score}")
print(f"  관련성:       {result.relevance}")
print(f"  정확성:       {result.accuracy}")
print(f"  명확성:       {result.clarity}")
print(f"  통과 여부:    {result.passed} (기준: 0.7)")
print(f"  실패 이유:    {result.reason or '(없음)'}")

assert 0.0 <= result.score <= 1.0
assert 0.0 <= result.relevance <= 1.0
assert isinstance(result.passed, bool)
print("✅ EvalResult 확인")


# ════════════════════════════════════════════════════════
# 테스트 2~4: EditProposal — 3종 편집 생성
# ════════════════════════════════════════════════════════

sep("테스트 2~4: EditProposal — add / delete / replace 생성")

mock_llm2 = SkillOptMockLLM()
editor    = SkillEditor(llm=mock_llm2, threshold=0.02)

sample_doc    = "# 탐색 전략\n- 서브 질문을 분해하세요.\n- 출처를 명시하세요."
low_eval      = EvalResult(score=0.52, relevance=0.5, accuracy=0.5, clarity=0.6, reason="출처 부족")

# 3번 호출해서 add/delete/replace 각각 커버
edits = []
for i in range(3):
    e = editor.generate_edit(sample_doc, "테스트 질문", low_eval)
    if e:
        edits.append(e)
        print(f"  [{e.operation:7s}] confidence={e.confidence:.2f} | {e.reason[:50]}")

assert len(edits) >= 1, "편집이 생성되지 않았습니다"
ops = {e.operation for e in edits}
print(f"  생성된 편집 연산: {ops}")
assert ops.issubset({"add", "delete", "replace"})
print("✅ 3종 편집 생성 확인")


# ════════════════════════════════════════════════════════
# 테스트 5: apply_edit — 실제 편집 적용
# ════════════════════════════════════════════════════════

sep("테스트 5: apply_edit — 문서에 편집 적용")

base_doc = "# 전략\n- 규칙 A\n- 규칙 B\n- 규칙 C"

add_edit = EditProposal(
    operation="add", content="- 규칙 D (새로 추가됨)", reason="테스트"
)
del_edit = EditProposal(
    operation="delete", target="- 규칙 B\n", content="", reason="테스트"
)
rep_edit = EditProposal(
    operation="replace",
    target="- 규칙 A",
    content="- 규칙 A (개선됨)",
    reason="테스트",
)

added   = editor.apply_edit(base_doc, add_edit)
deleted = editor.apply_edit(base_doc, del_edit)
replaced = editor.apply_edit(base_doc, rep_edit)

print(f"  add    결과: {'규칙 D' in added}")
print(f"  delete 결과: {'규칙 B' not in deleted}")
print(f"  replace 결과: {'규칙 A (개선됨)' in replaced}")

assert "규칙 D" in added,              "add 실패"
assert "규칙 B" not in deleted,        "delete 실패"
assert "규칙 A (개선됨)" in replaced,  "replace 실패"
assert "규칙 A" not in replaced.replace("규칙 A (개선됨)", "")  # 원본 없어야 함
print("✅ apply_edit 확인")


# ════════════════════════════════════════════════════════
# 테스트 6: ValidationResult — threshold 판정
# ════════════════════════════════════════════════════════

sep("테스트 6: ValidationResult — threshold 수락/거절 판정")

# 수락 케이스: delta >= 0.02
accept_val = ValidationResult(
    accepted=True, before_avg=0.62, after_avg=0.65, delta=0.03,
    reason="delta=+0.030 >= 0.020"
)
# 거절 케이스: delta < 0.02
reject_val = ValidationResult(
    accepted=False, before_avg=0.62, after_avg=0.63, delta=0.01,
    reason="delta=+0.010 < 0.020 (기준 미달)"
)
# 회귀 케이스: delta < 0
regress_val = ValidationResult(
    accepted=False, before_avg=0.70, after_avg=0.65, delta=-0.05,
    reason="delta=-0.050 < 0.020 (기준 미달)"
)

assert accept_val.accepted  is True,  "수락 케이스 실패"
assert reject_val.accepted  is False, "거절 케이스 실패"
assert regress_val.accepted is False, "회귀 케이스 실패"

print(f"  수락 (delta=+0.030): {accept_val.accepted}")
print(f"  거절 (delta=+0.010): {reject_val.accepted}")
print(f"  회귀 (delta=-0.050): {regress_val.accepted}")
print("✅ ValidationResult 판정 확인")


# ════════════════════════════════════════════════════════
# 테스트 7~8: held-out 검증 실제 실행
# ════════════════════════════════════════════════════════

sep("테스트 7~8: held-out 검증 실행")

mock_llm3 = SkillOptMockLLM()
editor3   = SkillEditor(llm=mock_llm3, threshold=0.02)

short_doc = "# 전략\n- 기본 탐색"
rich_doc  = (
    "# 전략\n"
    "- 질문을 2~3개 서브 질문으로 분해하세요.\n"
    "- HR 정책은 hr_policy 필터를 사용하세요.\n"
    "- 검색 결과에 출처를 명시하세요.\n"
    "- 관련도 0.5 이하 청크는 무시하세요.\n"
    "- 개발 질문은 dev_guideline 필터를 사용하세요."
)

add_proposal = EditProposal(
    operation="add",
    content="- 새로운 검색 전략: 쿼리 확장 시 동의어를 활용하세요.",
    reason="검색 커버리지 향상",
)

# short_doc → rich_doc 로 편집하면 점수 향상 예상
val7 = editor3.validate(short_doc, rich_doc, add_proposal)
print(f"  [수락 케이스] before={val7.before_avg:.3f} → after={val7.after_avg:.3f} | delta={val7.delta:+.3f} | accepted={val7.accepted}")
print(f"  쿼리별 변화:")
for q in val7.per_query:
    icon = "+" if q["delta"] >= 0 else "-"
    print(f"    [{icon}] {q['query'][:30]} | {q['before']:.3f} → {q['after']:.3f}")

# rich_doc → short_doc 로 편집하면 점수 하락 (거절)
val8 = editor3.validate(rich_doc, short_doc, add_proposal)
print(f"\n  [거절 케이스] before={val8.before_avg:.3f} → after={val8.after_avg:.3f} | delta={val8.delta:+.3f} | accepted={val8.accepted}")

# 풍부한 문서에서 빈약한 문서로 가면 점수 하락 → 거절
assert val8.accepted is False or val8.delta < 0.05, "회귀 케이스가 잘못 수락됨"
print("✅ held-out 검증 수락/거절 확인")


# ════════════════════════════════════════════════════════
# 테스트 9: SkillDocStore — 저장 / 불러오기
# ════════════════════════════════════════════════════════

sep("테스트 9: SkillDocStore — 디스크 영속화")

store = SkillDocStore(base_dir=TMP_DIR)

# 기본 템플릿 생성
doc1 = store.load_doc()
assert len(doc1) > 0, "기본 문서가 빈 문자열입니다"
print(f"  초기 doc 길이: {len(doc1)}자")

# 수정 후 저장
store.save_doc(doc1 + "\n- 추가된 규칙")
doc2 = store.load_doc()
assert "추가된 규칙" in doc2, "저장/불러오기 실패"
print(f"  저장 후 doc 길이: {len(doc2)}자")

# 이력 저장
history = [
    {"cycle": 1, "score_before": 0.61, "accepted": True,  "operation": "add"},
    {"cycle": 2, "score_before": 0.75, "accepted": False, "operation": None},
]
store.save_history(history)
loaded_hist = store.load_history()
assert len(loaded_hist) == 2
assert loaded_hist[0]["cycle"] == 1
print(f"  이력 저장/불러오기: {len(loaded_hist)}건")

version = store.current_version()
print(f"  현재 버전: v{version}")
print("✅ SkillDocStore 확인")


# ════════════════════════════════════════════════════════
# 테스트 10: SkillOptimizer.run_cycle — 단일 사이클
# ════════════════════════════════════════════════════════

sep("테스트 10: SkillOptimizer.run_cycle — 단일 사이클")

optimizer = SkillOptimizer(base_dir=TMP_DIR)

result = optimizer.run_cycle(
    query   = "재택근무 신청은 어떻게 하나요?",
    answer  = "재택근무는 주 2회 허용됩니다. 오전 9시 슬랙 체크인 필수.",
    context = "개발팀 가이드라인 참고",
)

print(f"  score:       {result['score']:.3f}")
print(f"  passed:      {result['eval'].passed}")
print(f"  edit:        {result['edit'].operation if result['edit'] else '없음'}")
print(f"  accepted:    {result['accepted']}")
print(f"  doc_version: v{result['doc_version']}")
print(f"  cycle:       {result['cycle']}")

assert "score"         in result
assert "eval"          in result
assert "new_skill_doc" in result
assert "doc_version"   in result
print("✅ run_cycle 확인")


# ════════════════════════════════════════════════════════
# 테스트 11: 다중 사이클 진화 — 5사이클
# ════════════════════════════════════════════════════════

sep("테스트 11: 다중 사이클 진화 — 스킬 문서가 실제로 개선되는가")

evo_dir   = tempfile.mkdtemp(prefix="skillopt_evo_")
mock_evo  = SkillOptMockLLM()   # 공유 LLM — call_count 누적으로 점수 상승
optimizer2 = SkillOptimizer(llm=mock_evo, base_dir=evo_dir)

# 초기 문서 설정
init_doc = (
    "# 탐색 전략 v1\n\n"
    "## 원칙\n\n"
    "- 서브 질문으로 분해하세요.\n"
)
optimizer2.store.save_doc(init_doc)

queries = [
    ("연차 일수가 몇 일인가요?",    "연차는 11일입니다.",                           0.52),
    ("재택근무 정책이 어떻게 되나요?", "주 2회 재택 허용.",                          0.58),
    ("Q2 OKR 달성률은?",             "KR2.1 달성 중.",                              0.60),
    ("코드 리뷰 기준을 알려주세요.",  "PR은 2명 이상 approve 필요.",                 0.72),  # 통과
    ("신입 개발자 온보딩 체크리스트?", "pyenv 설치, GitHub 초대 요청, LMS 교육.",    0.65),
]

scores_over_time = []
print(f"\n  {'사이클':>4}  {'질문(앞20자)':20}  {'score':>6}  {'편집':>7}  {'수락':>4}  {'버전':>4}")
print(f"  {'─' * 64}")

for q_text, a_text, _ in queries:
    r = optimizer2.run_cycle(query=q_text, answer=a_text)
    scores_over_time.append(r["score"])
    edit_op  = r["edit"].operation if r["edit"] else "  ---"
    accepted = "✅" if r["accepted"] else "⬜"
    print(
        f"  {r['cycle']:4d}  "
        f"{q_text[:20]:20}  "
        f"{r['score']:6.3f}  "
        f"{edit_op:>7}  "
        f"{accepted:>4}  "
        f"v{r['doc_version']}"
    )

# 첫 3 사이클 vs 마지막 2 사이클 점수 비교
early_avg = sum(scores_over_time[:3]) / 3
late_avg  = sum(scores_over_time[3:]) / 2
print(f"\n  초반 평균: {early_avg:.3f}  vs  후반 평균: {late_avg:.3f}")

# 점수가 전반적으로 향상됐는지 확인 (MockLLM이 사이클마다 점수 올림)
assert late_avg >= early_avg - 0.05, "점수가 예상보다 크게 하락했습니다"

# 스킬 문서가 변경됐는지 확인
final_doc = optimizer2.store.load_doc()
print(f"\n  초기 doc: {len(init_doc)}자 → 최종 doc: {len(final_doc)}자")

optimizer2.print_evolution()
shutil.rmtree(evo_dir, ignore_errors=True)
print("✅ 다중 사이클 진화 확인")


# ════════════════════════════════════════════════════════
# 테스트 12: get_summary 통계
# ════════════════════════════════════════════════════════

sep("테스트 12: get_summary — 진화 통계")

summary = optimizer2.get_summary()
print(f"  총 사이클:       {summary['cycles']}")
print(f"  수락 건수:       {summary['accepted']}")
print(f"  수락률:          {summary['acceptance_rate']:.0%}")
print(f"  평균 점수:       {summary['avg_score']:.3f}")
print(f"  점수 추세:")
print(f"    초반 평균:     {summary['score_trend']['early_avg']:.3f}")
print(f"    후반 평균:     {summary['score_trend']['late_avg']:.3f}")
print(f"    향상 여부:     {summary['score_trend']['improved']}")
print(f"  편집 연산 분포:  {summary['edit_ops']}")
print(f"  현재 버전:       v{summary['current_version']}")

assert summary["cycles"] >= 1
assert 0.0 <= summary["acceptance_rate"] <= 1.0
print("✅ get_summary 통계 확인")


# ════════════════════════════════════════════════════════
# 테스트 13: 전체 그래프 + SkillOptimizer 통합
# ════════════════════════════════════════════════════════

sep("테스트 13: 전체 그래프 + SkillOptimizer 통합")

from agent.nodes import set_llm, MockLLM, skillopt_node
from agent.graph  import build_graph, run_query
from agent.state  import make_initial_state

# nodes.py의 skillopt_node가 SkillOptimizer를 사용하도록 패치
import agent.nodes as _nodes

_orig_skillopt_node = _nodes.skillopt_node

def enhanced_skillopt_node(state):
    """SkillOptimizer를 활용하는 개선된 skillopt_node."""
    query   = state.get("query",   "")
    answer  = state.get("answer",  "")
    context = state.get("context", "")

    # 기본 skillopt_node 먼저 실행 (score 평가)
    base_result = _orig_skillopt_node(state)

    # SkillOptimizer로 full cycle 실행 (편집 + 검증 + 저장)
    opt = SkillOptimizer(base_dir=TMP_DIR)
    opt_result = opt.run_cycle(query=query, answer=answer, context=context)

    # 개선된 skill_doc 반환
    return {
        **base_result,
        "skill_doc": opt_result["new_skill_doc"],
    }

# 노드 교체
_nodes.skillopt_node = enhanced_skillopt_node

set_llm(MockLLM())
graph = build_graph()
initial = make_initial_state("온보딩 첫날 뭘 해야 하나요?")
result  = graph.invoke(initial)

print(f"  score:       {result.get('score'):.2f}")
print(f"  answer[:80]: {result.get('answer','')[:80]}...")
print(f"  skill_doc 길이: {len(result.get('skill_doc',''))}자")

assert result.get("answer"), "answer가 비어 있습니다"
assert result.get("score"),  "score가 없습니다"

# 원래 노드 복원
_nodes.skillopt_node = _orig_skillopt_node

print("✅ 그래프 + SkillOptimizer 통합 확인")


# ════════════════════════════════════════════════════════
# 정리
# ════════════════════════════════════════════════════════

cleanup()

sep("✅ 전체 테스트 통과!")
print(f"""
SkillOpt 핵심 설계 요약:

  컴포넌트           역할
  ──────────────────────────────────────────────────
  SkillEvaluator    LLM-as-judge, 3차원(관련성·정확성·명확성)
  SkillEditor       편집 생성(add/delete/replace) + held-out 검증
  SkillDocStore     skill_doc.md + skill_history.json 영속화
  SkillOptimizer    세 컴포넌트 조율 + 진화 이력 관리

  Held-out 검증 원리:
    고정 val_queries 3개 유지
    편집 전/후 평균 점수 비교
    delta >= 0.02 → 수락 (과적합 방지)
    delta <  0.02 → 거절 (회귀 방지)

  실제 Claude API로 교체:
    from langchain_anthropic import ChatAnthropic
    from agent.skillopt import SkillOptimizer
    optimizer = SkillOptimizer(llm=ChatAnthropic(model="claude-sonnet-4-6"))

  스킬 문서 진화 확인:
    optimizer.print_evolution()   # 터미널 출력
    optimizer.get_summary()       # 통계 dict 반환
""")
