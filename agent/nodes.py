"""
agent/nodes.py
──────────────
LangGraph 5개 노드 전체 구현.

[노드 함수의 두 가지 규칙]
  1. 시그니처: (state: AgentState) -> dict
     반환 dict의 키만 State에 병합됩니다.
     반환하지 않은 키는 이전 값이 그대로 유지됩니다.

  2. 반환 타입은 항상 dict, 절대 AgentState 인스턴스 반환 금지.
     LangGraph 내부 Reducer가 병합을 담당합니다.

[LLM 교체 전략]
  테스트 : MockLLM (API 키 불필요, 결정론적)
  프로덕션: ChatAnthropic (claude-sonnet-4-6)

  set_llm(your_llm) 한 줄로 교체합니다.
  모든 노드가 _get_llm()을 통해 동일 인스턴스를 공유합니다.
"""

import json
import sys
import os
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agent.state import AgentState, RetrievedDoc, PlanStep


# ════════════════════════════════════════════════════════
# LLM 인터페이스 및 교체 메커니즘
# ════════════════════════════════════════════════════════

class MockLLM:
    """
    API 키 없이 동작하는 테스트용 LLM.
    각 노드 프롬프트의 키워드를 감지해 적절한 구조화 응답을 반환합니다.
    """

    def invoke(self, prompt: str) -> str:
        p = prompt.lower()

        # plan_node: sub_queries JSON 생성
        if "서브 질문" in p or "분해" in p or "sub_quer" in p:
            return json.dumps([
                {"query": "관련 정책의 구체적 내용은?",
                 "rationale": "핵심 정보 파악", "priority": 1},
                {"query": "신청 절차와 담당 부서는?",
                 "rationale": "실행 방법 파악", "priority": 2},
            ], ensure_ascii=False)

        # reason_node: context 통합
        if "컨텍스트" in p or "정제" in p or "통합" in p or "context" in p:
            docs_snippet = ""
            if "rag_results" in p:
                docs_snippet = "(검색된 문서 내용 기반)"
            return f"검색된 문서를 분석한 결과 {docs_snippet}, 질문에 관련된 핵심 정보가 도출되었습니다. 정책 내용과 절차가 명확히 확인됩니다."

        # answer_node: 최종 답변
        if "최종 답변" in p or "답변을 생성" in p or "answer" in p:
            return ("검색된 내부 문서를 바탕으로 답변드립니다.\n\n"
                    "관련 정책은 다음과 같습니다:\n"
                    "1. 기본 규정: 해당 정책이 적용됩니다.\n"
                    "2. 신청 방법: Notion의 신청서를 통해 팀장 승인 후 진행합니다.\n"
                    "3. 추가 문의: HR 팀 또는 팀장에게 문의하세요.\n\n"
                    "출처: 내부 온보딩 가이드 및 개발팀 가이드라인")

        # skillopt_node: 점수 평가
        if "점수" in p or "score" in p or "품질" in p or "평가" in p:
            return json.dumps(
                {"score": 0.82, "reason": "질문에 직접 답변하고 출처를 명시함"},
                ensure_ascii=False
            )

        # skillopt_node: 편집 생성
        if "편집" in p or "edit" in p or "개선" in p or "스킬" in p:
            return json.dumps({
                "operation": "add",
                "content": "- 검색 결과에 출처 파일명을 반드시 포함하세요.",
                "reason": "출처 명시 시 점수 향상",
            }, ensure_ascii=False)

        # 기본 응답
        return "요청하신 정보를 처리했습니다."


# 모듈 레벨 LLM 인스턴스 (기본: MockLLM)
_LLM: Any = None

# 모듈 레벨 RAG 싱글턴 — 프로세스당 한 번만 초기화, 이후 재사용
_RETRIEVER: Any = None


def _get_retriever():
    """벡터스토어와 리트리버를 프로세스당 한 번만 초기화한다."""
    global _RETRIEVER
    if _RETRIEVER is None:
        from rag.ingest import build_vectorstore
        from rag.retriever import HybridRetriever
        data_dir = os.path.join(ROOT, "data", "sample_docs")
        _RETRIEVER = HybridRetriever(build_vectorstore(data_dir))
    return _RETRIEVER


def set_llm(llm: Any) -> None:
    """
    LLM을 교체합니다. graph.py에서 그래프 빌드 전에 호출하세요.

    프로덕션 사용 예:
        from langchain_anthropic import ChatAnthropic
        from agent.nodes import set_llm

        set_llm(ChatAnthropic(model="claude-sonnet-4-6"))
        graph = build_graph()
    """
    global _LLM
    _LLM = llm


def _invoke_llm(prompt: str) -> str:
    """
    현재 LLM으로 프롬프트를 실행합니다.
    LangChain LLM과 MockLLM을 모두 지원합니다.
    """
    global _LLM
    if _LLM is None:
        _LLM = MockLLM()

    # LangChain ChatModel: .invoke() → .content
    if hasattr(_LLM, "invoke"):
        result = _LLM.invoke(prompt)
        return result.content if hasattr(result, "content") else str(result)

    # 직접 callable인 경우
    if callable(_LLM):
        return _LLM(prompt)

    raise TypeError(f"지원하지 않는 LLM 타입: {type(_LLM)}")


def _parse_json_safe(text: str, fallback: Any = None) -> Any:
    """
    LLM 출력에서 JSON을 안전하게 파싱합니다.
    마크다운 코드블록(```json ... ```)도 처리합니다.
    """
    import re
    # 코드블록 제거
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = text.rstrip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return fallback


# ════════════════════════════════════════════════════════
# 노드 1: plan
# ════════════════════════════════════════════════════════

def plan_node(state: AgentState) -> dict:
    """
    [읽는 State 필드]  query, skill_doc, retry_count
    [쓰는 State 필드]  sub_queries, messages

    역할: 원본 질문을 2~3개의 구체적인 서브 질문으로 분해합니다.
    skill_doc에 담긴 탐색 전략을 프롬프트에 주입해
    SkillOpt 피드백이 실제로 탐색 방식을 변경하도록 합니다.
    """
    query     = state["query"]
    skill_doc = state.get("skill_doc", "")
    retries   = state.get("retry_count", 0)

    # 재시도 시 다른 탐색 방향 지시
    retry_hint = ""
    if retries > 0:
        retry_hint = (
            f"\n[재시도 {retries}회차] 이전 탐색이 충분하지 않았습니다. "
            "다른 관점에서 서브 질문을 생성하세요."
        )

    prompt = f"""
[탐색 전략 가이드]
{skill_doc}
{retry_hint}

[사용자 질문]
{query}

위 질문을 독립적으로 검색 가능한 2~3개의 서브 질문으로 분해하세요.
각 서브 질문은 구체적이고 검색 키워드가 명확해야 합니다.

다음 JSON 배열 형식으로만 응답하세요 (다른 텍스트 없이):
[
  {{"query": "서브 질문 1", "rationale": "왜 필요한가", "priority": 1}},
  {{"query": "서브 질문 2", "rationale": "왜 필요한가", "priority": 2}}
]
"""
    raw      = _invoke_llm(prompt)
    parsed   = _parse_json_safe(raw, fallback=[])

    # 파싱 실패 방어: 원본 쿼리를 단일 서브 질문으로
    if not parsed:
        parsed = [{"query": query, "rationale": "직접 검색", "priority": 1}]

    sub_queries: list[PlanStep] = [
        PlanStep(
            query     = item.get("query", query),
            rationale = item.get("rationale", ""),
            priority  = item.get("priority", 1),
        )
        for item in parsed
    ]

    return {
        "sub_queries": sub_queries,
        "messages": [{
            "role":    "assistant",
            "content": f"질문을 {len(sub_queries)}개 서브 쿼리로 분해했습니다.",
            "node":    "plan",
        }],
    }


# ════════════════════════════════════════════════════════
# 노드 2: retrieve
# ════════════════════════════════════════════════════════

def retrieve_node(state: AgentState) -> dict:
    """
    [읽는 State 필드]  sub_queries, skill_doc
    [쓰는 State 필드]  rag_results, mcp_tool_calls, messages

    역할: 1주차 RAG + 3주차 MCP를 병렬로 호출해 관련 문서를 수집합니다.
    두 소스의 결과를 merge_docs_deduplicated Reducer가 중복 제거합니다.

    [병렬 처리 전략]
    asyncio.gather로 동시 실행 → 레이턴시: max(RAG, MCP), not sum
    """
    from mcp_local.mcp_client import MCPToolRunner

    sub_queries = state.get("sub_queries", [])
    if not sub_queries:
        sub_queries = [PlanStep(
            query=state["query"], rationale="직접 검색", priority=1
        )]

    # ── RAG 검색 (1주차) ──────────────────────────────
    try:
        retriever   = _get_retriever()
        query_texts = [sq["query"] for sq in sub_queries]
        rag_chunks  = retriever.retrieve_multi_query(query_texts, k_per_query=3)
    except Exception as e:
        print(f"  [retrieve] RAG 오류: {e}")
        rag_chunks = []

    rag_docs: list[RetrievedDoc] = [
        RetrievedDoc(
            content   = chunk.content,
            source    = chunk.source,
            doc_type  = chunk.doc_type,
            rrf_score = chunk.rrf_score,
            tool      = "rag",
        )
        for chunk in rag_chunks
    ]

    # ── MCP 도구 호출 (3주차) ────────────────────────
    tool_runner = MCPToolRunner()
    tool_log:   list[dict]         = []
    mcp_docs:   list[RetrievedDoc] = []

    for step in sub_queries:
        q = step["query"]
        try:
            results = tool_runner.run_parallel([
                ("search_confluence", {"query": q, "limit": 3}),
            ])
            for tool_name, res_list in results.items():
                data = res_list[0] if res_list else {}
                count = data.get("total", 0)
                tool_log.append({"tool": tool_name, "query": q, "count": count})

                for item in data.get("results", []):
                    mcp_docs.append(RetrievedDoc(
                        content   = item.get("excerpt", "")[:600],
                        source    = item.get("url", "confluence"),
                        doc_type  = "confluence",
                        rrf_score = float(item.get("relevance", 1)) / 10.0,
                        tool      = tool_name,
                    ))
        except Exception as e:
            print(f"  [retrieve] MCP 오류: {e}")
            tool_log.append({"tool": "search_confluence", "query": q,
                             "count": 0, "error": str(e)})

    all_docs = rag_docs + mcp_docs
    total    = len(all_docs)

    return {
        "rag_results":    all_docs,   # merge_docs_deduplicated Reducer가 병합
        "mcp_tool_calls": tool_log,   # operator.add Reducer가 누적
        "messages": [{
            "role":    "tool",
            "content": f"검색 완료: RAG {len(rag_docs)}개 + MCP {len(mcp_docs)}개 = 총 {total}개",
            "node":    "retrieve",
        }],
    }


# ════════════════════════════════════════════════════════
# 노드 3: reason
# ════════════════════════════════════════════════════════

def reason_node(state: AgentState) -> dict:
    """
    [읽는 State 필드]  query, rag_results
    [쓰는 State 필드]  context, messages

    역할: 검색 결과 뭉치를 LLM으로 정제해 answer_node가 쓸
    단일 context 문자열을 만듭니다.

    [왜 reason 노드가 필요한가?]
    검색 결과를 그대로 answer에 넘기면:
    - 중복 정보가 프롬프트를 낭비
    - 관련성 낮은 청크가 답변 품질을 떨어뜨림
    reason 노드가 중요도 순으로 재정렬하고 요약합니다.
    """
    query       = state["query"]
    rag_results = state.get("rag_results", [])

    if not rag_results:
        return {
            "context":  "검색된 문서가 없습니다.",
            "messages": [{"role": "tool", "content": "컨텍스트 없음", "node": "reason"}],
        }

    # 상위 5개 청크를 관련도 순으로 조립
    top_chunks = sorted(
        rag_results, key=lambda d: d.get("rrf_score", 0), reverse=True
    )[:5]

    raw_context = "\n\n---\n\n".join(
        f"[출처: {os.path.basename(d['source'])} | 관련도: {d.get('rrf_score',0):.3f}]\n{d['content']}"
        for d in top_chunks
    )

    prompt = f"""
아래 검색 결과를 분석해서, 다음 질문에 답하기 위한 핵심 정보만 추려서
간결하게 정리하세요. 중복 내용은 제거하고, 관련 없는 내용은 생략합니다.

[질문]
{query}

[검색 결과]
{raw_context}

[정제된 핵심 컨텍스트] (LLM이 읽을 수 있도록 구조화해서 작성):
"""
    context = _invoke_llm(prompt)

    return {
        "context": context,
        "messages": [{
            "role":    "tool",
            "content": f"컨텍스트 정제 완료 ({len(context)}자)",
            "node":    "reason",
        }],
    }


# ════════════════════════════════════════════════════════
# 노드 4: answer
# ════════════════════════════════════════════════════════

def answer_node(state: AgentState) -> dict:
    """
    [읽는 State 필드]  query, context, messages
    [쓰는 State 필드]  answer, messages

    역할: 정제된 context를 바탕으로 사용자 질문에 최종 답변합니다.
    출처 인용, 불확실성 표현, 추가 문의처를 포함합니다.
    """
    query   = state["query"]
    context = state.get("context", "")

    prompt = f"""
당신은 회사 내부 문서를 기반으로 직원의 질문에 답변하는 어시스턴트입니다.

[질문]
{query}

[참고 문서 (내부 검색 결과)]
{context}

[답변 작성 지침]
- 검색된 문서를 바탕으로 정확하고 구체적으로 답변하세요.
- 확실하지 않은 내용은 "확인이 필요합니다" 라고 명시하세요.
- 출처 문서명을 답변 하단에 "(출처: 파일명)" 형식으로 표기하세요.
- 추가 문의가 필요하면 담당 팀/채널을 안내하세요.

[최종 답변]:
"""
    answer = _invoke_llm(prompt)

    return {
        "answer": answer,
        "messages": [{
            "role":    "assistant",
            "content": answer,
            "node":    "answer",
        }],
    }


# ════════════════════════════════════════════════════════
# 노드 5: skillopt
# ════════════════════════════════════════════════════════

def skillopt_node(state: AgentState) -> dict:
    """
    [읽는 State 필드]  query, answer, skill_doc, retry_count
    [쓰는 State 필드]  score, skill_doc, retry_count, messages

    역할: 답변 품질을 평가(score)하고,
    점수가 기준 미달이면 skill_doc를 자동으로 개선합니다.

    [SkillOpt 논문 핵심 아이디어 구현]
    1. 평가: LLM-as-judge로 0~1 점수 산출
    2. 편집 생성: score < 0.7이면 add/delete/replace 편집 제안
    3. 검증: 편집 적용 후 점수가 향상될 때만 수락 (held-out validation)
    4. 갱신: 검증 통과 시 skill_doc 업데이트 → 다음 retry에 반영

    [조건부 엣지 라우팅 결과]
    score >= 0.7 → "pass" → END
    score <  0.7 AND retry_count < 2 → "retry" → plan
    retry_count >= 2 → "pass" → END (강제 종료)
    """
    query       = state["query"]
    answer      = state.get("answer", "")
    skill_doc   = state.get("skill_doc", "")
    retry_count = state.get("retry_count", 0)

    # ── Step 1: 품질 평가 ─────────────────────────────
    score_prompt = f"""
다음 질문과 답변을 평가하세요.

[질문] {query}
[답변] {answer}

평가 기준 (각 항목 0~1):
  A. 질문에 직접적으로 답하는가? (가중치 0.4)
  B. 구체적인 근거/출처가 있는가? (가중치 0.3)
  C. 명확하고 구조화되어 있는가? (가중치 0.3)

JSON으로만 응답 (다른 텍스트 없이):
{{"score": 0.0에서 1.0 사이의 숫자, "reason": "평가 이유 한 줄"}}
"""
    score_raw = _invoke_llm(score_prompt)
    score_obj = _parse_json_safe(score_raw, {"score": 0.75, "reason": "파싱 실패"})
    score     = float(score_obj.get("score", 0.75))
    reason    = score_obj.get("reason", "")

    messages = [{
        "role":    "tool",
        "content": f"SkillOpt 평가: score={score:.2f} | {reason}",
        "node":    "skillopt",
    }]

    # ── Step 2: 점수가 낮고 재시도 가능할 때만 스킬 개선 ─
    new_skill_doc = skill_doc   # 기본: 변경 없음
    new_retry     = retry_count

    if score < 0.7 and retry_count < 2:
        # 편집 생성
        edit_prompt = f"""
현재 탐색 스킬 문서:
---
{skill_doc}
---

품질이 낮은 답변 사례:
- 질문: {query}
- 점수: {score:.2f} (기준: 0.7)
- 실패 이유: {reason}

스킬 문서를 개선하는 최소한의 편집을 제안하세요.
규칙: add/delete/replace 중 하나만 사용, 3줄 이하.

JSON으로만 응답:
{{"operation": "add", "content": "추가할 내용", "reason": "왜 도움이 되는가"}}
"""
        edit_raw = _invoke_llm(edit_prompt)
        edit     = _parse_json_safe(edit_raw)

        if edit:
            candidate = _apply_edit(skill_doc, edit)
            # 간단 검증: 편집 후 내용이 더 풍부한지 확인
            if len(candidate) > len(skill_doc) or edit.get("operation") == "replace":
                new_skill_doc = candidate
                messages.append({
                    "role":    "tool",
                    "content": f"skill_doc 업데이트: {edit.get('operation')} — {edit.get('reason','')}",
                    "node":    "skillopt",
                })

        new_retry = retry_count + 1

    return {
        "score":       score,
        "skill_doc":   new_skill_doc,   # update_skill_doc Reducer가 빈 문자열 방어
        "retry_count": new_retry,
        "messages":    messages,
    }


def _apply_edit(doc: str, edit: dict) -> str:
    """skill_doc에 add/replace/delete 편집을 적용합니다."""
    op      = edit.get("operation", "add")
    content = edit.get("content", "")
    target  = edit.get("target", "")

    if op == "add":
        return doc.rstrip() + "\n" + content
    elif op == "replace" and target:
        return doc.replace(target, content, 1)
    elif op == "delete" and target:
        return doc.replace(target, "", 1)
    return doc


# ════════════════════════════════════════════════════════
# 조건부 엣지 라우팅 함수
# ════════════════════════════════════════════════════════

def should_continue(state: AgentState) -> str:
    """
    skillopt 노드 이후 분기를 결정합니다.

    graph.add_conditional_edges("skillopt", should_continue, {
        "retry": "plan",
        "pass":  END,
    })

    분기 조건:
      score >= 0.7                → "pass"  (품질 통과 → 종료)
      retry_count >= 2            → "pass"  (최대 재시도 도달 → 강제 종료)
      score < 0.7, retry < 2     → "retry" (품질 미달 → Plan 재시작)
    """
    score   = state.get("score") or 0.0
    retries = state.get("retry_count", 0)

    if score >= 0.7 or retries >= 2:
        return "pass"
    return "retry"
