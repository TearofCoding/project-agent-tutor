"""
agent/skillopt.py
─────────────────
SkillOpt 논문(2605.23904)의 핵심 알고리즘 완전 구현.

[논문 핵심 아이디어]
  1. 스킬을 외부 텍스트 문서로 관리 → 모델 가중치 수정 없음
  2. 텍스트 공간 옵티마이저: add / delete / replace 편집 3종
  3. Held-out 검증: 편집 적용 후 고정 쿼리셋 점수가 오를 때만 수락
  4. 반복 사이클로 스킬 문서가 점점 정교해짐

[이 파일의 역할]
  - SkillEvaluator  : LLM-as-judge 다차원 점수 산출
  - SkillEditor     : 편집 제안 생성 + held-out 검증
  - SkillDocStore   : skill_doc.md + 이력 JSON 영속화
  - SkillOptimizer  : 세 컴포넌트를 조율하는 메인 클래스
  - run_cycle()     : skillopt_node에서 호출하는 단일 진입점
"""

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ════════════════════════════════════════════════════════
# 데이터 클래스
# ════════════════════════════════════════════════════════

@dataclass
class EvalResult:
    """LLM-as-judge 평가 결과."""
    score: float                        # 종합 점수 0~1
    relevance: float                    # 관련성 (0~1)
    accuracy: float                     # 정확성 (0~1)
    clarity: float                      # 명확성 (0~1)
    reason: str                         # 실패 원인 (score < 0.7 시 상세)

    @property
    def passed(self) -> bool:
        return self.score >= 0.7


@dataclass
class EditProposal:
    """SkillOpt이 제안하는 단일 편집."""
    operation: Literal["add", "delete", "replace"]
    content: str                        # 추가/교체할 내용
    target: str = ""                    # delete/replace 시 대상 텍스트
    reason: str = ""                    # 이 편집이 필요한 이유
    confidence: float = 0.8             # 0~1, 편집 확신도


@dataclass
class ValidationResult:
    """Held-out 검증 결과."""
    accepted: bool
    before_avg: float                   # 편집 전 검증셋 평균 점수
    after_avg: float                    # 편집 후 검증셋 평균 점수
    delta: float                        # after - before
    per_query: list[dict] = field(default_factory=list)   # 쿼리별 점수 변화
    reason: str = ""


@dataclass
class HistoryEntry:
    """스킬 문서 진화 이력 한 줄."""
    timestamp: str
    cycle: int                          # 누적 사이클 번호
    query: str                          # 트리거 쿼리
    score_before: float
    score_after: Optional[float]        # None = 편집 없음 / 거절
    operation: Optional[str]            # "add" / "delete" / "replace" / None
    edit_reason: str
    accepted: bool
    delta: float
    doc_version: int                    # 수락 시 버전 증가


# ════════════════════════════════════════════════════════
# MockLLM (API 키 없이 테스트용)
# ════════════════════════════════════════════════════════

class SkillOptMockLLM:
    """
    SkillOpt 전용 Mock LLM.
    호출 횟수에 따라 점수가 점진적으로 향상되는 시뮬레이션.
    """
    def __init__(self):
        self._call_count = 0
        self._base_score = 0.58         # 초기 점수 (개선 여지 있음)

    def invoke(self, prompt: str) -> str:
        self._call_count += 1
        p = prompt.lower()

        # ── 평가 요청 ──────────────────────────────────
        if "relevance" in p or "accuracy" in p or "관련성" in p or "정확성" in p:
            # 점수가 사이클마다 조금씩 오름 (SkillOpt 효과 시뮬레이션)
            improvement = min(0.28, self._call_count * 0.03)
            score = min(0.98, self._base_score + improvement)
            rel   = min(1.0, score + 0.05)
            acc   = min(1.0, score - 0.02)
            cla   = min(1.0, score + 0.03)
            reason = "" if score >= 0.7 else "출처 정보 부족, 서브 쿼리가 너무 광범위함"
            return json.dumps({
                "score": round(score, 3),
                "relevance": round(rel, 3),
                "accuracy": round(acc, 3),
                "clarity": round(cla, 3),
                "reason": reason,
            }, ensure_ascii=False)

        # ── 편집 생성 요청 ─────────────────────────────
        if "편집" in p or "edit" in p or "개선안" in p:
            ops = ["add", "delete", "replace"]
            op  = ops[self._call_count % 3]
            edits = {
                "add": {
                    "operation": "add",
                    "content": "- 검색 결과에 파일명을 항상 포함하세요: (출처: filename.txt)\n- 관련도 0.5 이하 청크는 무시하세요.",
                    "target": "",
                    "reason": "출처 명시 강제로 정확성 점수 향상",
                    "confidence": 0.85,
                },
                "delete": {
                    "operation": "delete",
                    "content": "",
                    "target": "- 서브 질문이 서로 중복되지 않도록 하세요.",
                    "reason": "중복 경고는 LLM이 자연스럽게 처리함",
                    "confidence": 0.72,
                },
                "replace": {
                    "operation": "replace",
                    "content": "- 질문을 **2개의 핵심 서브 질문**으로 분해하세요. 3개는 너무 많아 집중도를 낮춥니다.",
                    "target": "- 질문을 **2~3개의 독립적인 서브 질문**으로 분해하세요. 각 서브 질문은 단독으로 검색 가능해야 합니다.",
                    "reason": "서브 쿼리 2개로 제한 시 집중도 향상",
                    "confidence": 0.79,
                },
            }
            return json.dumps(edits[op], ensure_ascii=False)

        return json.dumps({"score": 0.75, "reason": "기본 응답"}, ensure_ascii=False)

    def reset(self):
        self._call_count = 0
        self._base_score = 0.58


# ════════════════════════════════════════════════════════
# SkillEvaluator — LLM-as-judge 평가기
# ════════════════════════════════════════════════════════

class SkillEvaluator:
    """
    답변 품질을 3개 차원으로 평가하는 LLM-as-judge.

    [3개 차원]
      relevance (0.4 가중치): 질문에 직접 답했는가
      accuracy  (0.3 가중치): 구체적 근거/출처가 있는가
      clarity   (0.3 가중치): 명확하고 구조화되어 있는가
    """

    WEIGHTS = {"relevance": 0.4, "accuracy": 0.3, "clarity": 0.3}

    def __init__(self, llm=None):
        self._llm = llm or SkillOptMockLLM()

    def evaluate(self, query: str, answer: str, context: str = "") -> EvalResult:
        prompt = f"""
다음 질문과 답변을 3개 차원에서 0.0~1.0으로 평가하세요.

[질문] {query}
[답변] {answer[:800]}
[참고 컨텍스트] {context[:300] if context else "(없음)"}

평가 기준:
  relevance (0~1): 질문에 직접적으로 답했는가?
  accuracy  (0~1): 구체적인 근거·출처가 포함되었는가?
  clarity   (0~1): 명확하고 읽기 쉽게 구성되었는가?

JSON으로만 응답:
{{"score": 0.0~1.0, "relevance": 0.0~1.0, "accuracy": 0.0~1.0, "clarity": 0.0~1.0, "reason": "점수가 낮다면 그 이유"}}
"""
        raw    = self._invoke(prompt)
        parsed = self._parse_json(raw, {})

        score = parsed.get("score")
        if score is None:
            # 가중 평균으로 재계산
            r = parsed.get("relevance", 0.7)
            a = parsed.get("accuracy",  0.7)
            c = parsed.get("clarity",   0.7)
            score = (r * 0.4) + (a * 0.3) + (c * 0.3)

        return EvalResult(
            score     = round(float(score),                          3),
            relevance = round(float(parsed.get("relevance", 0.7)),   3),
            accuracy  = round(float(parsed.get("accuracy",  0.7)),   3),
            clarity   = round(float(parsed.get("clarity",   0.7)),   3),
            reason    = parsed.get("reason", ""),
        )

    def _invoke(self, prompt: str) -> str:
        result = self._llm.invoke(prompt)
        return result.content if hasattr(result, "content") else str(result)

    @staticmethod
    def _parse_json(text: str, fallback):
        import re
        text = re.sub(r"```(?:json)?\s*", "", text).strip().rstrip("`")
        try:
            return json.loads(text)
        except Exception:
            return fallback


# ════════════════════════════════════════════════════════
# SkillEditor — 편집 생성 + Held-out 검증
# ════════════════════════════════════════════════════════

class SkillEditor:
    """
    편집을 생성하고 held-out 검증 세트로 품질 게이팅합니다.

    [Held-out 검증 원리]
    - 고정된 val_queries 3~5개를 유지합니다.
    - 편집 후 이 쿼리들의 평균 score를 비교합니다.
    - delta > threshold (기본 0.02) 일 때만 수락합니다.
    - 이렇게 하면 특정 사례에 과적합되는 것을 막습니다.
    """

    def __init__(
        self,
        llm=None,
        evaluator: SkillEvaluator = None,
        val_queries: list[str] = None,
        threshold: float = 0.02,
    ):
        self._llm       = llm or SkillOptMockLLM()
        self._evaluator = evaluator or SkillEvaluator(llm)
        self.threshold  = threshold
        self.val_queries = val_queries or [
            "우리 회사 연차 일수는 몇 일인가요?",
            "신규 입사자 온보딩 첫날 해야 할 일은?",
            "Q2 OKR 달성률이 어떻게 되나요?",
        ]

    def generate_edit(
        self, skill_doc: str, query: str, eval_result: EvalResult
    ) -> Optional[EditProposal]:
        """
        평가 결과를 바탕으로 스킬 문서 편집을 제안합니다.

        [편집 선택 기준]
          add     : 스킬에 없는 새로운 지식이 필요할 때
          delete  : 잘못되거나 불필요한 규칙이 있을 때
          replace : 부분적으로 맞지만 개선이 필요할 때
        """
        if eval_result.passed:
            return None   # 점수 통과 → 편집 불필요

        prompt = f"""
현재 탐색 스킬 문서:
---
{skill_doc}
---

품질 미달 사례:
  질문: {query}
  종합 점수: {eval_result.score:.2f} (기준: 0.7)
  관련성: {eval_result.relevance:.2f} | 정확성: {eval_result.accuracy:.2f} | 명확성: {eval_result.clarity:.2f}
  실패 이유: {eval_result.reason}

가장 효과적인 편집 하나를 제안하세요.
규칙: add/delete/replace 중 하나, 변경 범위 최소화.

JSON으로만 응답:
{{
  "operation": "add",
  "content": "추가할 내용 (add/replace 시)",
  "target": "삭제/교체할 원본 텍스트 (delete/replace 시, 정확히 일치해야 함)",
  "reason": "이 편집이 점수를 높이는 이유",
  "confidence": 0.0~1.0
}}
"""
        raw    = self._invoke(prompt)
        parsed = SkillEvaluator._parse_json(raw, None)
        if not parsed:
            return None

        return EditProposal(
            operation  = parsed.get("operation", "add"),
            content    = parsed.get("content", ""),
            target     = parsed.get("target", ""),
            reason     = parsed.get("reason", ""),
            confidence = float(parsed.get("confidence", 0.8)),
        )

    def apply_edit(self, doc: str, edit: EditProposal) -> str:
        """스킬 문서에 편집을 적용합니다."""
        if edit.operation == "add":
            return doc.rstrip() + "\n\n" + edit.content.strip()
        elif edit.operation == "delete" and edit.target:
            return doc.replace(edit.target, "", 1)
        elif edit.operation == "replace" and edit.target:
            return doc.replace(edit.target, edit.content, 1)
        return doc

    def validate(
        self, current_doc: str, edited_doc: str, edit: EditProposal
    ) -> ValidationResult:
        """
        Held-out 검증: 현재 vs 편집 후 문서로 각 검증 쿼리 점수를 비교합니다.

        [실제 프로덕션에서의 검증]
        이상적으로는 full 그래프를 돌려야 하지만 비용이 큽니다.
        여기서는 '스킬 문서가 val_query에 얼마나 관련있는가'를
        LLM-as-judge로 간소화합니다.
        실제 배포 시에는 plan_node만 실행해 sub_queries 품질을 비교하는
        라이트 검증을 권장합니다.
        """
        before_scores, after_scores, per_query = [], [], []

        for vq in self.val_queries:
            # 현재 문서로 가상 답변 품질 추정
            b_score = self._estimate_skill_score(current_doc, vq)
            a_score = self._estimate_skill_score(edited_doc,  vq)
            before_scores.append(b_score)
            after_scores.append(a_score)
            per_query.append({
                "query":  vq[:40],
                "before": round(b_score, 3),
                "after":  round(a_score, 3),
                "delta":  round(a_score - b_score, 3),
            })

        before_avg = sum(before_scores) / len(before_scores)
        after_avg  = sum(after_scores)  / len(after_scores)
        delta      = after_avg - before_avg
        accepted   = delta >= self.threshold

        return ValidationResult(
            accepted   = accepted,
            before_avg = round(before_avg, 3),
            after_avg  = round(after_avg,  3),
            delta      = round(delta,       4),
            per_query  = per_query,
            reason     = (
                f"delta={delta:+.3f} >= {self.threshold}" if accepted
                else f"delta={delta:+.3f} < {self.threshold} (기준 미달)"
            ),
        )

    def _estimate_skill_score(self, skill_doc: str, query: str) -> float:
        """
        스킬 문서가 주어진 쿼리에 얼마나 적합한지 추정합니다.
        키워드 매칭 + 문서 길이 기반 휴리스틱 (프로덕션에서는 LLM 대체).
        """
        import re
        q_words  = set(re.sub(r"[^\w]", " ", query).split())
        doc_text = skill_doc.lower()

        # 쿼리 단어 커버리지
        coverage = sum(1 for w in q_words if w in doc_text) / max(len(q_words), 1)

        # 문서 풍부도 (더 많은 전략 = 더 높은 점수)
        richness = min(1.0, len(skill_doc) / 800)

        # 특수 규칙 수 (bullet points)
        rule_count = doc_text.count("- ")
        rule_bonus = min(0.15, rule_count * 0.02)

        base  = 0.55 + coverage * 0.25 + richness * 0.1 + rule_bonus
        # LLM이 진짜 호출되면 약간의 랜덤성 시뮬레이션
        import random
        noise = random.uniform(-0.03, 0.03)
        return round(min(0.98, max(0.4, base + noise)), 3)

    def _invoke(self, prompt: str) -> str:
        result = self._llm.invoke(prompt)
        return result.content if hasattr(result, "content") else str(result)


# ════════════════════════════════════════════════════════
# SkillDocStore — 영속화 레이어
# ════════════════════════════════════════════════════════

class SkillDocStore:
    """
    skill_doc.md와 skill_history.json을 디스크에 저장·불러옵니다.

    [파일 구조]
      {base_dir}/skill_doc.md        ← 현재 스킬 문서
      {base_dir}/skill_history.json  ← 이력 (버전, 점수, 편집 내역)
    """

    def __init__(self, base_dir: str = None):
        self.base_dir   = Path(base_dir or ROOT)
        self.doc_path   = self.base_dir / "skill_doc.md"
        self.hist_path  = self.base_dir / "skill_history.json"

    def load_doc(self) -> str:
        if self.doc_path.exists():
            return self.doc_path.read_text(encoding="utf-8")
        # 파일 없으면 기본 템플릿
        default = (
            "# 탐색 전략 문서 (v1)\n\n"
            "## 핵심 원칙\n\n"
            "- 질문을 2~3개의 구체적인 서브 질문으로 분해하세요.\n"
            "- 검색 결과에 출처를 명시하세요.\n"
        )
        self.save_doc(default)
        return default

    def save_doc(self, content: str) -> None:
        self.doc_path.write_text(content, encoding="utf-8")

    def load_history(self) -> list[dict]:
        if self.hist_path.exists():
            try:
                return json.loads(self.hist_path.read_text(encoding="utf-8"))
            except Exception:
                return []
        return []

    def save_history(self, history: list[dict]) -> None:
        self.hist_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    def current_version(self) -> int:
        history = self.load_history()
        accepted = [h for h in history if h.get("accepted")]
        return len(accepted) + 1


# ════════════════════════════════════════════════════════
# SkillOptimizer — 메인 조율자
# ════════════════════════════════════════════════════════

class SkillOptimizer:
    """
    SkillEvaluator + SkillEditor + SkillDocStore를 조율합니다.

    [사용 예]
        optimizer = SkillOptimizer()
        result = optimizer.run_cycle(
            query="질문",
            answer="대답",
        )
        print(result["new_skill_doc"])
        print(optimizer.get_summary())
    """

    def __init__(
        self,
        llm=None,
        base_dir: str = None,
        val_queries: list[str] = None,
        threshold: float = 0.02,
    ):
        # 공유 LLM 인스턴스 (MockLLM 사용 시 call_count 공유로 점수 상승 시뮬레이션)
        shared_llm = llm or SkillOptMockLLM()

        self.store     = SkillDocStore(base_dir)
        self.evaluator = SkillEvaluator(shared_llm)
        self.editor    = SkillEditor(
            llm         = shared_llm,
            evaluator   = self.evaluator,
            val_queries = val_queries,
            threshold   = threshold,
        )
        self._history: list[dict] = self.store.load_history()
        self._cycle   = len(self._history)

    # ── 메인 진입점 ─────────────────────────────────

    def run_cycle(
        self,
        query:   str,
        answer:  str,
        context: str = "",
    ) -> dict:
        """
        단일 SkillOpt 사이클을 실행합니다.

        흐름:
          1. 평가  → EvalResult (score 산출)
          2. 조건  → score < 0.7이면 편집 생성
          3. 검증  → held-out 세트로 편집 테스트
          4. 수락  → delta >= threshold이면 skill_doc 업데이트 + 저장

        Args:
            query:   사용자 질문
            answer:  에이전트 생성 답변
            context: RAG 검색 컨텍스트 (선택)

        Returns:
            {
                "score":          float,
                "eval":           EvalResult,
                "edit":           EditProposal | None,
                "validation":     ValidationResult | None,
                "new_skill_doc":  str,
                "doc_version":    int,
                "cycle":          int,
            }
        """
        self._cycle += 1
        skill_doc = self.store.load_doc()

        # ── Step 1: 평가 ──────────────────────────
        eval_result = self.evaluator.evaluate(query, answer, context)

        edit       = None
        validation = None
        new_doc    = skill_doc
        accepted   = False

        # ── Step 2 & 3: 점수 미달 시 편집 + 검증 ──
        if not eval_result.passed:
            edit = self.editor.generate_edit(skill_doc, query, eval_result)

            if edit:
                edited_doc = self.editor.apply_edit(skill_doc, edit)
                validation = self.editor.validate(skill_doc, edited_doc, edit)

                if validation.accepted:
                    new_doc  = edited_doc
                    accepted = True
                    self.store.save_doc(new_doc)  # 디스크 저장

        # ── Step 4: 이력 기록 ──────────────────────
        version = self.store.current_version()
        entry   = HistoryEntry(
            timestamp    = datetime.now().isoformat(timespec="seconds"),
            cycle        = self._cycle,
            query        = query,
            score_before = eval_result.score,
            score_after  = validation.after_avg if validation else None,
            operation    = edit.operation if edit else None,
            edit_reason  = edit.reason if edit else "점수 통과, 편집 불필요",
            accepted     = accepted,
            delta        = validation.delta if validation else 0.0,
            doc_version  = version if accepted else (version - 1),
        )
        self._history.append(asdict(entry))
        self.store.save_history(self._history)

        return {
            "score":         eval_result.score,
            "eval":          eval_result,
            "edit":          edit,
            "validation":    validation,
            "new_skill_doc": new_doc,
            "doc_version":   version if accepted else (version - 1),
            "cycle":         self._cycle,
            "accepted":      accepted,
        }

    # ── 이력 조회 ───────────────────────────────────

    def get_history(self) -> list[dict]:
        return self._history

    def get_summary(self) -> dict:
        """SkillOpt 전체 실행 요약 통계를 반환합니다."""
        if not self._history:
            return {"cycles": 0, "accepted": 0, "avg_score": 0.0}

        scores   = [h["score_before"] for h in self._history]
        accepted = [h for h in self._history if h["accepted"]]

        # 점수 추세: 첫 절반 vs 후반 절반
        mid   = len(scores) // 2 or 1
        early = sum(scores[:mid]) / mid
        late  = sum(scores[mid:]) / max(len(scores) - mid, 1)

        ops = {}
        for h in accepted:
            op = h.get("operation", "none")
            ops[op] = ops.get(op, 0) + 1

        return {
            "cycles":      len(self._history),
            "accepted":    len(accepted),
            "acceptance_rate": round(len(accepted) / len(self._history), 2),
            "avg_score":   round(sum(scores) / len(scores), 3),
            "score_trend": {
                "early_avg": round(early, 3),
                "late_avg":  round(late,  3),
                "improved":  late > early,
            },
            "edit_ops": ops,
            "current_version": self.store.current_version(),
        }

    def print_evolution(self):
        """스킬 문서 진화 과정을 터미널에 출력합니다."""
        print(f"\n{'═' * 60}")
        print("  SkillOpt 진화 이력")
        print(f"{'═' * 60}")

        for h in self._history:
            icon   = "✅" if h["accepted"] else "⬜"
            op_str = f"[{h['operation']:7s}]" if h["operation"] else "[  ---  ]"
            delta  = f"{h['delta']:+.3f}" if h["delta"] != 0.0 else "  ---  "
            print(
                f"  {icon} Cycle {h['cycle']:2d} | "
                f"score={h['score_before']:.2f} | "
                f"{op_str} | "
                f"delta={delta} | "
                f"v{h['doc_version']}"
            )
            if h["accepted"]:
                print(f"      └─ {h['edit_reason'][:65]}")

        summary = self.get_summary()
        print(f"\n  총 {summary['cycles']} 사이클 | "
              f"수락 {summary['accepted']}건 ({summary['acceptance_rate']:.0%}) | "
              f"평균 점수 {summary['avg_score']:.3f}")
        print(f"  점수 추세: {summary['score_trend']['early_avg']:.3f} "
              f"→ {summary['score_trend']['late_avg']:.3f} "
              f"({'향상' if summary['score_trend']['improved'] else '유지'})")
        print(f"  현재 버전: v{summary['current_version']}")
        print('═' * 60)
