"""
mcp/server.py
─────────────
기업 문서 탐색 에이전트용 MCP Server.

[MCP란?]
Model Context Protocol은 LLM 에이전트와 외부 도구 사이의
표준 통신 인터페이스입니다. 이 서버는:
  1. list_tools() 로 사용 가능한 도구 목록을 광고하고
  2. call_tool()  로 도구를 실제 실행합니다.

[실행 방식 - 두 가지]
  A) 독립 프로세스 (stdio): python -m mcp.server
     LangGraph 프로세스와 stdin/stdout으로 통신합니다.

  B) 인-프로세스 (테스트/단순 배포):
     mcp/client.py의 InProcessMCPClient가 직접 함수를 호출합니다.
     이 파일이 구현하는 방식입니다.

[구현된 도구 4개]
  1. search_confluence  — Confluence REST API 검색
  2. read_pdf_file      — 로컬 PDF 파일 내용 추출
  3. web_search         — DuckDuckGo 무료 웹 검색
  4. list_indexed_docs  — 1주차 RAG 인덱스 문서 목록 조회
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp.server import Server
from mcp import types
Tool        = types.Tool
TextContent = types.TextContent

# 프로젝트 루트 경로 (mcp/server.py → 상위 디렉토리)
ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")


# ════════════════════════════════════════════════════════
# MCP Server 인스턴스
# ════════════════════════════════════════════════════════

app = Server("enterprise-doc-server")


# ════════════════════════════════════════════════════════
# 1. Tool 목록 등록
# ════════════════════════════════════════════════════════

@app.list_tools()
async def list_tools() -> list[Tool]:
    """
    LLM이 어떤 도구를 쓸 수 있는지 알 수 있도록 스키마를 반환합니다.

    Tool의 description은 LLM이 어떤 상황에 이 도구를 쓸지 결정하는
    핵심 프롬프트입니다. 명확하고 구체적으로 작성하세요.
    """
    return [
        Tool(
            name="search_confluence",
            description=(
                "Confluence Wiki에서 키워드로 문서를 검색합니다. "
                "회사 내부 정책, 프로세스 문서, 프로젝트 기술 문서를 찾을 때 사용하세요. "
                "HR 정책, 온보딩 가이드, OKR, 개발 가이드라인 검색에 적합합니다."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "검색할 키워드 또는 구문 (한국어 가능)",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "반환할 최대 결과 수 (기본: 5)",
                        "default": 5,
                    },
                    "space_key": {
                        "type": "string",
                        "description": "특정 Confluence 스페이스로 범위 제한 (선택, 예: 'HR', 'DEV')",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="read_pdf_file",
            description=(
                "로컬에 저장된 PDF 파일의 텍스트를 추출합니다. "
                "계약서, 보고서, 규정집 등 PDF 문서의 특정 내용을 읽을 때 사용하세요. "
                "list_indexed_docs로 사용 가능한 파일 목록을 먼저 확인하세요."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "file_name": {
                        "type": "string",
                        "description": "읽을 PDF 파일명 (예: 'employee_handbook.pdf')",
                    },
                    "page_range": {
                        "type": "string",
                        "description": "읽을 페이지 범위 (선택, 예: '1-3', '5', '전체')",
                        "default": "전체",
                    },
                    "search_keyword": {
                        "type": "string",
                        "description": "PDF 내에서 찾을 키워드 (선택). 지정 시 해당 단락만 반환.",
                    },
                },
                "required": ["file_name"],
            },
        ),
        Tool(
            name="web_search",
            description=(
                "웹에서 최신 정보를 검색합니다. "
                "내부 문서에 없는 외부 정보, 최신 뉴스, 기술 문서, "
                "법률·규정 변경사항을 찾을 때 사용하세요. "
                "내부 문서 검색이 실패하거나 정보가 오래된 경우에 보완적으로 사용합니다."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "검색 쿼리 (구체적일수록 좋습니다)",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "반환할 검색 결과 수 (기본: 3, 최대: 10)",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="list_indexed_docs",
            description=(
                "1주차 RAG 파이프라인에 인덱싱된 문서 목록을 반환합니다. "
                "어떤 문서가 검색 가능한지 확인하거나, "
                "read_pdf_file 호출 전 정확한 파일명을 확인할 때 사용하세요."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_type": {
                        "type": "string",
                        "description": "필터할 문서 타입 (선택: 'hr_policy', 'dev_guideline', 'okr', 'general')",
                    },
                },
                "required": [],
            },
        ),
    ]


# ════════════════════════════════════════════════════════
# 2. Tool 실행 핸들러
# ════════════════════════════════════════════════════════

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """
    에이전트가 도구를 호출하면 이 함수가 실제 실행을 담당합니다.

    반환값은 항상 list[TextContent]입니다.
    에러 발생 시에도 예외를 던지지 않고 에러 메시지를 TextContent로 감쌉니다.
    (예외를 던지면 LangGraph 그래프 전체가 중단됩니다.)
    """
    try:
        if name == "search_confluence":
            return await _search_confluence(**arguments)
        elif name == "read_pdf_file":
            return await _read_pdf_file(**arguments)
        elif name == "web_search":
            return await _web_search(**arguments)
        elif name == "list_indexed_docs":
            return await _list_indexed_docs(**arguments)
        else:
            return [TextContent(type="text", text=f"알 수 없는 도구: {name}")]
    except Exception as e:
        # 도구 실패를 에러가 아닌 데이터로 반환 → 에이전트가 대처 가능
        return [TextContent(
            type="text",
            text=json.dumps({
                "error": True,
                "tool": name,
                "message": str(e),
                "hint": "다른 도구를 시도하거나 쿼리를 변경해보세요.",
            }, ensure_ascii=False)
        )]


# ════════════════════════════════════════════════════════
# 3. 도구 구현체
# ════════════════════════════════════════════════════════

async def _search_confluence(
    query: str,
    limit: int = 5,
    space_key: str = None,
) -> list[TextContent]:
    """
    Confluence REST API v2로 문서를 검색합니다.

    [실제 배포 시 설정]
    환경변수:
      CONFLUENCE_URL      = https://your-domain.atlassian.net
      CONFLUENCE_EMAIL    = your@email.com
      CONFLUENCE_API_TOKEN = your-api-token (Atlassian 계정 설정에서 발급)

    [CQL 쿼리 문법 참고]
      text ~ "검색어"           → 전문 검색
      space = "HR"              → 스페이스 필터
      type = "page"             → 페이지만
      lastModified > "2024-01-01" → 날짜 필터
    """
    confluence_url = os.getenv("CONFLUENCE_URL")
    email         = os.getenv("CONFLUENCE_EMAIL")
    api_token     = os.getenv("CONFLUENCE_API_TOKEN")

    # 실제 API가 설정되지 않은 경우: 로컬 샘플 문서로 Mock 검색
    if not all([confluence_url, email, api_token]):
        return await _mock_confluence_search(query, limit, space_key)

    try:
        import httpx

        cql = f'text ~ "{query}" AND type = "page"'
        if space_key:
            cql += f' AND space = "{space_key}"'

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                f"{confluence_url}/wiki/rest/api/content/search",
                params={"cql": cql, "limit": limit, "expand": "body.storage"},
                auth=(email, api_token),
            )
            resp.raise_for_status()
            data = resp.json()

        results = []
        for page in data.get("results", []):
            # HTML 태그 제거
            body_html = page.get("body", {}).get("storage", {}).get("value", "")
            body_text = re.sub(r"<[^>]+>", " ", body_html).strip()

            results.append({
                "title": page["title"],
                "url": f"{confluence_url}/wiki{page['_links']['webui']}",
                "excerpt": body_text[:500],
                "space": page.get("space", {}).get("key", ""),
                "last_updated": page.get("version", {}).get("when", ""),
            })

        return [TextContent(
            type="text",
            text=json.dumps({
                "tool": "search_confluence",
                "query": query,
                "total": len(results),
                "results": results,
            }, ensure_ascii=False, indent=2),
        )]

    except Exception as e:
        # API 실패 시 Mock으로 폴백
        return await _mock_confluence_search(query, limit, space_key)


async def _mock_confluence_search(
    query: str, limit: int, space_key: str
) -> list[TextContent]:
    """
    Confluence API 없이 로컬 샘플 문서를 검색하는 Mock 구현.
    개발/테스트 환경에서 실제 API 없이도 동작합니다.
    """
    data_dir = ROOT / "data" / "sample_docs"
    results  = []

    for txt_file in sorted(data_dir.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        # 단순 키워드 포함 여부로 관련성 판단
        query_words = query.lower().split()
        score = sum(1 for w in query_words if w in content.lower())
        if score > 0:
            results.append({
                "title":       txt_file.stem.replace("_", " ").title(),
                "url":         f"file://{txt_file}",
                "excerpt":     content[:400],
                "space":       space_key or "LOCAL",
                "relevance":   score,
                "source":      "mock",
            })

    results.sort(key=lambda r: r["relevance"], reverse=True)
    return [TextContent(
        type="text",
        text=json.dumps({
            "tool":    "search_confluence",
            "query":   query,
            "source":  "mock (CONFLUENCE_URL 미설정)",
            "total":   len(results[:limit]),
            "results": results[:limit],
        }, ensure_ascii=False, indent=2),
    )]


async def _read_pdf_file(
    file_name: str,
    page_range: str = "전체",
    search_keyword: str = None,
) -> list[TextContent]:
    """
    로컬 PDF 파일에서 텍스트를 추출합니다.

    [지원 형식]
      - data/sample_docs/ 디렉토리의 PDF 파일
      - pypdf 라이브러리로 텍스트 추출

    [page_range 형식]
      "전체"  → 전체 페이지
      "1-3"  → 1~3 페이지
      "5"    → 5 페이지만
    """
    # 경로 탐색 순서: data/sample_docs → data → 절대경로
    search_paths = [
        ROOT / "data" / "sample_docs" / file_name,
        ROOT / "data" / file_name,
        Path(file_name),
    ]
    file_path = next((p for p in search_paths if p.exists()), None)

    # .txt 파일도 지원 (테스트용)
    if file_path is None and not file_name.endswith(".pdf"):
        txt_name  = file_name.replace(".pdf", ".txt")
        txt_paths = [ROOT / "data" / "sample_docs" / txt_name, ROOT / "data" / txt_name]
        file_path = next((p for p in txt_paths if p.exists()), None)

    if file_path is None:
        # 파일 없으면 사용 가능한 목록을 힌트로 제공
        available = [p.name for p in (ROOT / "data" / "sample_docs").glob("*.*")]
        return [TextContent(
            type="text",
            text=json.dumps({
                "error":     True,
                "message":   f"파일을 찾을 수 없습니다: {file_name}",
                "available": available,
            }, ensure_ascii=False),
        )]

    # PDF 처리
    if file_path.suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            pages  = _resolve_page_range(page_range, len(reader.pages))
            text   = "\n\n".join(
                f"[페이지 {i+1}]\n{reader.pages[i].extract_text() or '(텍스트 없음)'}"
                for i in pages
            )
        except ImportError:
            text = f"pypdf 미설치. pip install pypdf 후 재시도하세요."
    else:
        # txt 파일 직접 읽기
        text = file_path.read_text(encoding="utf-8")

    # 키워드 필터링
    if search_keyword:
        paras    = text.split("\n\n")
        kw_lower = search_keyword.lower()
        matched  = [p for p in paras if kw_lower in p.lower()]
        text     = f"\n\n[키워드 '{search_keyword}' 포함 단락 {len(matched)}개]\n\n" + \
                   "\n\n---\n\n".join(matched) if matched else \
                   f"키워드 '{search_keyword}'를 찾을 수 없습니다."

    return [TextContent(
        type="text",
        text=json.dumps({
            "tool":       "read_pdf_file",
            "file":       file_path.name,
            "page_range": page_range,
            "keyword":    search_keyword,
            "char_count": len(text),
            "content":    text[:3000],   # 최대 3000자
        }, ensure_ascii=False, indent=2),
    )]


def _resolve_page_range(page_range: str, total_pages: int) -> range:
    """'1-3', '5', '전체' → range 객체로 변환."""
    if page_range in ("전체", "all", ""):
        return range(total_pages)
    if "-" in page_range:
        start, end = page_range.split("-")
        return range(int(start) - 1, min(int(end), total_pages))
    return range(int(page_range) - 1, int(page_range))


async def _web_search_tavily(query: str, num_results: int) -> list[dict]:
    """TAVILY_API_KEY가 있을 때 Tavily API로 검색합니다."""
    from tavily import AsyncTavilyClient
    client = AsyncTavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    resp = await client.search(query, max_results=num_results)
    return [
        {
            "type":    "web",
            "title":   r.get("title", ""),
            "url":     r.get("url", ""),
            "snippet": r.get("content", ""),
            "source":  "Tavily",
        }
        for r in resp.get("results", [])
    ]


async def _web_search_duckduckgo(query: str, num_results: int) -> list[dict]:
    """API 키 없이 DuckDuckGo Instant Answer API로 검색합니다."""
    import httpx
    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(
            "https://api.duckduckgo.com/",
            params={
                "q": query,
                "format": "json",
                "no_html": "1",
                "skip_disambig": "1",
            },
            headers={"User-Agent": "enterprise-doc-agent/1.0"},
        )
        resp.raise_for_status()
        data = resp.json()

    results = []
    if data.get("Abstract"):
        results.append({
            "type":    "abstract",
            "title":   data.get("Heading", query),
            "url":     data.get("AbstractURL", ""),
            "snippet": data["Abstract"],
            "source":  data.get("AbstractSource", ""),
        })
    for topic in data.get("RelatedTopics", [])[:num_results]:
        if "Text" in topic and "FirstURL" in topic:
            results.append({
                "type":    "related",
                "title":   topic.get("Text", "")[:80],
                "url":     topic["FirstURL"],
                "snippet": topic["Text"],
                "source":  "DuckDuckGo",
            })
    return results


async def _web_search(
    query: str,
    num_results: int = 3,
) -> list[TextContent]:
    """
    웹을 검색합니다.
    TAVILY_API_KEY 환경변수가 설정되면 Tavily API를, 없으면 DuckDuckGo를 사용합니다.
    """
    try:
        if os.getenv("TAVILY_API_KEY"):
            results = await _web_search_tavily(query, num_results)
        else:
            results = await _web_search_duckduckgo(query, num_results)

        if not results:
            results = _mock_web_results(query)

        return [TextContent(
            type="text",
            text=json.dumps({
                "tool":    "web_search",
                "query":   query,
                "total":   len(results),
                "results": results[:num_results],
            }, ensure_ascii=False, indent=2),
        )]

    except Exception:
        return [TextContent(
            type="text",
            text=json.dumps({
                "tool":    "web_search",
                "query":   query,
                "source":  "mock (네트워크 오류)",
                "results": _mock_web_results(query),
            }, ensure_ascii=False, indent=2),
        )]


def _mock_web_results(query: str) -> list[dict]:
    """네트워크 불가 환경용 Mock 웹 검색 결과."""
    return [{
        "type":    "mock",
        "title":   f"{query} 관련 정보",
        "url":     "https://example.com",
        "snippet": f"'{query}'에 대한 Mock 검색 결과입니다. 실제 배포 시 DuckDuckGo 또는 Tavily API를 사용합니다.",
        "source":  "mock",
    }]


async def _list_indexed_docs(doc_type: str = None) -> list[TextContent]:
    """
    1주차 RAG 파이프라인에 인덱싱된 문서 목록을 반환합니다.
    에이전트가 어떤 파일을 read_pdf_file로 열 수 있는지 사전 확인할 때 유용합니다.
    """
    data_dir = ROOT / "data" / "sample_docs"
    docs = []

    type_map = {
        "onboarding": "hr_policy",
        "hr":         "hr_policy",
        "okr":        "okr",
        "dev":        "dev_guideline",
        "guideline":  "dev_guideline",
    }

    for f in sorted(data_dir.glob("*.*")):
        # 파일명에서 doc_type 추론
        inferred = "general"
        for keyword, dtype in type_map.items():
            if keyword in f.stem.lower():
                inferred = dtype
                break

        if doc_type and inferred != doc_type:
            continue

        size_kb = f.stat().st_size // 1024
        docs.append({
            "file_name":  f.name,
            "doc_type":   inferred,
            "size_kb":    size_kb,
            "path":       str(f.relative_to(ROOT)),
        })

    return [TextContent(
        type="text",
        text=json.dumps({
            "tool":       "list_indexed_docs",
            "filter":     doc_type or "전체",
            "total":      len(docs),
            "documents":  docs,
        }, ensure_ascii=False, indent=2),
    )]


# ════════════════════════════════════════════════════════
# 4. stdio 서버 진입점 (독립 프로세스 실행 시)
# ════════════════════════════════════════════════════════

async def _run_stdio_server():
    """
    MCP Server를 stdio 모드로 실행합니다.
    LangGraph가 subprocess로 이 서버를 실행하고 stdin/stdout으로 통신합니다.

    실행 방법:
        python -m mcp.server     # 또는
        python mcp/server.py
    """
    from mcp.server.stdio import stdio_server
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(_run_stdio_server())
