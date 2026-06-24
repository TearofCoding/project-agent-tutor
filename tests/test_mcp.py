"""
tests/test_mcp.py
─────────────────
MCP Server & Client 전체 동작을 검증하는 테스트.

python tests/test_mcp.py 로 실행.

테스트 항목:
  1. list_tools() — 4개 도구 등록 확인
  2. search_confluence — Mock 검색 (API 키 없이)
  3. read_pdf_file — .txt 파일 읽기 (PDF 대체)
  4. read_pdf_file — 없는 파일 → 에러 처리 확인
  5. web_search — Mock fallback 동작
  6. list_indexed_docs — 문서 목록 조회
  7. list_indexed_docs — doc_type 필터
  8. MCPToolRunner.run_parallel — 병렬 호출
  9. 에러 전파 — 잘못된 도구 이름
 10. LangGraph Retrieve 노드 시뮬레이션
"""

import sys
import os
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mcp_local.mcp_client import InProcessMCPClient, MCPToolRunner


def sep(title: str):
    print(f"\n{'─' * 55}")
    print(f"  {title}")
    print('─' * 55)


client = InProcessMCPClient()
runner = MCPToolRunner()


# ════════════════════════════════════════════════════════
# 테스트 1: list_tools
# ════════════════════════════════════════════════════════

sep("테스트 1: list_tools — 4개 도구 등록 확인")

tools = client.list_tools()
tool_names = [t["name"] for t in tools]

expected = ["search_confluence", "read_pdf_file", "web_search", "list_indexed_docs"]
for name in expected:
    assert name in tool_names, f"도구 미등록: {name}"

for t in tools:
    print(f"  [{t['name']}]")
    print(f"    설명: {t['description'][:60]}...")
    required = t["schema"].get("required", [])
    print(f"    필수 파라미터: {required}")

print("✅ list_tools 확인")


# ════════════════════════════════════════════════════════
# 테스트 2: search_confluence (Mock)
# ════════════════════════════════════════════════════════

sep("테스트 2: search_confluence — Mock 검색")

results = client.call_tool("search_confluence", {"query": "연차 휴가", "limit": 3})
assert len(results) == 1
data = results[0]

print(f"  쿼리: '연차 휴가'")
print(f"  총 결과: {data['total']}개")
print(f"  소스: {data.get('source', 'confluence')}")
for r in data["results"]:
    print(f"  - [{r.get('relevance', 0)}점] {r['title']}: {r['excerpt'][:60]}...")

assert data["total"] >= 0
print("✅ search_confluence (Mock) 확인")


# ════════════════════════════════════════════════════════
# 테스트 3: read_pdf_file — .txt 파일 읽기
# ════════════════════════════════════════════════════════

sep("테스트 3: read_pdf_file — 샘플 문서 읽기")

results = client.call_tool("read_pdf_file", {
    "file_name": "onboarding_guide.txt",
    "page_range": "전체",
})
data = results[0]

print(f"  파일: {data['file']}")
print(f"  문자 수: {data['char_count']}")
print(f"  내용 미리보기: {data['content'][:100]}...")

assert data["char_count"] > 0
assert "온보딩" in data["content"] or "입사" in data["content"]
print("✅ read_pdf_file 확인")


# ════════════════════════════════════════════════════════
# 테스트 4: read_pdf_file — 키워드 검색
# ════════════════════════════════════════════════════════

sep("테스트 4: read_pdf_file — 키워드 필터링")

results = client.call_tool("read_pdf_file", {
    "file_name":      "onboarding_guide.txt",
    "search_keyword": "연차",
})
data = results[0]

print(f"  키워드: '연차'")
print(f"  결과: {data['content'][:200]}...")

assert "연차" in data["content"]
print("✅ 키워드 필터링 확인")


# ════════════════════════════════════════════════════════
# 테스트 5: read_pdf_file — 없는 파일 에러 처리
# ════════════════════════════════════════════════════════

sep("테스트 5: read_pdf_file — 없는 파일 → 에러 응답")

results = client.call_tool("read_pdf_file", {"file_name": "nonexistent.pdf"})
data = results[0]

print(f"  에러 여부: {data.get('error', False)}")
print(f"  메시지: {data.get('message', '')}")
print(f"  사용 가능 파일: {data.get('available', [])}")

assert data.get("error") is True
assert "사용 가능" in data.get("message", "") or "available" in data
print("✅ 에러 처리 확인 (예외 대신 에러 응답 반환)")


# ════════════════════════════════════════════════════════
# 테스트 6: web_search (Mock fallback)
# ════════════════════════════════════════════════════════

sep("테스트 6: web_search — Mock fallback 확인")

results = client.call_tool("web_search", {
    "query": "한국 근로기준법 연차 일수",
    "num_results": 2,
})
data = results[0]

print(f"  쿼리: '{data['query']}'")
print(f"  결과 수: {len(data.get("results", []))}")
for r in data.get("results", [])[:2]:
    print(f"  - {r.get('title','')[:50]}")

assert len(data.get("results", [])) > 0
print("✅ web_search 확인")


# ════════════════════════════════════════════════════════
# 테스트 7: list_indexed_docs
# ════════════════════════════════════════════════════════

sep("테스트 7: list_indexed_docs — 전체 목록")

results = client.call_tool("list_indexed_docs", {})
data = results[0]

print(f"  총 문서: {data['total']}개")
for doc in data["documents"]:
    print(f"  - [{doc['doc_type']:15s}] {doc['file_name']} ({doc['size_kb']} KB)")

assert data["total"] >= 3
print("✅ list_indexed_docs 확인")


# ════════════════════════════════════════════════════════
# 테스트 8: list_indexed_docs — doc_type 필터
# ════════════════════════════════════════════════════════

sep("테스트 8: list_indexed_docs — doc_type='hr_policy' 필터")

results = client.call_tool("list_indexed_docs", {"doc_type": "hr_policy"})
data = results[0]

print(f"  hr_policy 문서만 필터: {data['total']}개")
for doc in data["documents"]:
    assert doc["doc_type"] == "hr_policy", f"필터 실패: {doc}"
    print(f"  - {doc['file_name']}")

print("✅ doc_type 필터 확인")


# ════════════════════════════════════════════════════════
# 테스트 9: 병렬 도구 호출 (MCPToolRunner)
# ════════════════════════════════════════════════════════

sep("테스트 9: MCPToolRunner.run_parallel — 병렬 호출")

parallel_results = runner.run_parallel([
    ("search_confluence", {"query": "OKR 현황"}),
    ("list_indexed_docs",  {}),
    ("web_search",         {"query": "기업 OKR 설정 방법"}),
])

print(f"  병렬 호출한 도구: {list(parallel_results.keys())}")
for tool_name, res_list in parallel_results.items():
    first = res_list[0]
    count = first.get("total", first.get("char_count", "?"))
    print(f"  [{tool_name}] 결과: {count}")

assert "search_confluence" in parallel_results
assert "list_indexed_docs"  in parallel_results
assert "web_search"         in parallel_results
print("✅ 병렬 도구 호출 확인")


# ════════════════════════════════════════════════════════
# 테스트 10: 잘못된 도구 이름 → 에러 응답
# ════════════════════════════════════════════════════════

sep("테스트 10: 잘못된 도구 이름 → 에러 응답 (예외 X)")

results = client.call_tool("nonexistent_tool", {})
data = results[0]

print(f"  raw 응답: {data}")
assert "nonexistent_tool" in str(data) or "알 수 없는" in str(data)
print("✅ 잘못된 도구 이름 — 예외 없이 에러 응답 반환")


# ════════════════════════════════════════════════════════
# 테스트 11: LangGraph Retrieve 노드 시뮬레이션
# ════════════════════════════════════════════════════════

sep("테스트 11: LangGraph Retrieve 노드 전체 시뮬레이션")

from agent.state import AgentState, RetrievedDoc, PlanStep, make_initial_state

def retrieve_node_with_mcp(state: AgentState) -> dict:
    """
    실제 LangGraph Retrieve 노드 구현 예시.
    sub_queries를 읽어 MCP 도구를 병렬 호출하고
    AgentState의 rag_results / mcp_tool_calls를 업데이트합니다.
    """
    tool_runner = MCPToolRunner()
    sub_queries  = state.get("sub_queries", [])

    if not sub_queries:
        # sub_queries가 없으면 원본 query로 직접 검색
        sub_queries = [PlanStep(
            query=state["query"], rationale="직접 검색", priority=1
        )]

    all_docs:  list[RetrievedDoc] = []
    tool_log:  list[dict]         = []

    for step in sub_queries:
        q = step["query"]

        # 병렬로 Confluence + 웹 검색
        results = tool_runner.run_parallel([
            ("search_confluence", {"query": q, "limit": 3}),
            ("web_search",        {"query": q, "num_results": 2}),
        ])

        # Confluence 결과 → RetrievedDoc 변환
        for tool_name, res_list in results.items():
            tool_data = res_list[0] if res_list else {}
            tool_log.append({
                "tool":  tool_name,
                "query": q,
                "count": tool_data.get("total", 0),
            })

            for item in tool_data.get("results", []):
                all_docs.append(RetrievedDoc(
                    content   = item.get("excerpt") or item.get("snippet", ""),
                    source    = item.get("url", "unknown"),
                    doc_type  = "confluence" if "confluence" in tool_name else "web",
                    rrf_score = float(item.get("relevance", 1)) / 10.0,
                    tool      = tool_name,
                ))

    return {
        "rag_results":    all_docs,
        "mcp_tool_calls": tool_log,
        "messages": [{
            "role":    "tool",
            "content": f"MCP 검색 완료: {len(all_docs)}개 문서, {len(tool_log)}개 툴 호출",
            "node":    "retrieve",
        }],
    }

# State 준비
initial = make_initial_state("우리 회사 재택근무 정책 알려줘")
initial["sub_queries"] = [
    PlanStep(query="재택근무 규정", rationale="정책 확인", priority=1),
]

# 노드 실행
update = retrieve_node_with_mcp(initial)

print(f"  검색된 문서: {len(update['rag_results'])}개")
print(f"  MCP 툴 호출: {len(update['mcp_tool_calls'])}회")
for log in update["mcp_tool_calls"]:
    print(f"    [{log['tool']}] '{log['query']}' → {log['count']}개")
print(f"  메시지: {update['messages'][0]['content']}")

assert len(update["rag_results"]) >= 0
assert len(update["mcp_tool_calls"]) >= 2
print("✅ LangGraph Retrieve 노드 시뮬레이션 완료")


# ════════════════════════════════════════════════════════
# 최종 요약
# ════════════════════════════════════════════════════════

sep("✅ 전체 테스트 통과!")
print("""
MCP Server 핵심 요약:

  파일                 역할
  ─────────────────────────────────────────────────
  mcp/server.py       도구 4개 구현 + stdio 서버 진입점
  mcp/client.py       LangGraph → MCP 브리지
                      (InProcessMCPClient / MCPToolRunner)

  도구                 실제 API              개발 환경
  ─────────────────────────────────────────────────
  search_confluence   Confluence REST API   Mock (로컬 txt)
  read_pdf_file       로컬 파일 시스템      .txt 파일 지원
  web_search          DuckDuckGo API        Mock fallback
  list_indexed_docs   RAG 인덱스 목록       항상 동작

  환경변수 (실제 배포 시)
  ─────────────────────────────────────────────────
  CONFLUENCE_URL       https://your-domain.atlassian.net
  CONFLUENCE_EMAIL     your@email.com
  CONFLUENCE_API_TOKEN Atlassian 계정에서 발급

다음 단계:
  → 4단계: LangGraph 노드 4개 연결 (agent/nodes.py + graph.py)
""")
