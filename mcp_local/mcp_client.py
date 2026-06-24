"""
mcp/client.py
─────────────
LangGraph Retrieve 노드에서 MCP Server의 도구를 호출하는 클라이언트.

[두 가지 클라이언트 모드]

  InProcessMCPClient (기본, 개발/단일 서버)
  ──────────────────────────────────────────
  MCP Server 함수를 같은 프로세스에서 직접 호출합니다.
  subprocess 오버헤드가 없어 빠르고 디버깅이 쉽습니다.

  SubprocessMCPClient (프로덕션, 서버 분리)
  ──────────────────────────────────────────
  python mcp/server.py 를 subprocess로 실행하고
  stdin/stdout JSON-RPC로 통신합니다.
  서버를 독립 배포하거나 여러 서버를 연결할 때 사용합니다.

[LangGraph 연결 방법]
  Retrieve 노드 안에서:
    client = InProcessMCPClient()
    results = client.call_tool("search_confluence", {"query": "휴가 정책"})
"""

import asyncio
import json

from mcp import types
TextContent = types.TextContent


# ════════════════════════════════════════════════════════
# 인-프로세스 클라이언트 (개발·테스트용)
# ════════════════════════════════════════════════════════

class InProcessMCPClient:
    """
    MCP Server를 같은 프로세스에서 직접 호출합니다.

    [사용 예]
        client = InProcessMCPClient()

        # 사용 가능한 도구 목록
        tools = client.list_tools()

        # 도구 호출
        results = client.call_tool("search_confluence", {"query": "연차"})
        for result in results:
            print(result["content"])  # 파싱된 JSON 내용
    """

    def __init__(self):
        # server.py의 핸들러 함수를 직접 임포트
        from mcp_local.mcp_server import call_tool as _call_tool
        from mcp_local.mcp_server import list_tools as _list_tools
        self._call_tool  = _call_tool
        self._list_tools = _list_tools

    def list_tools(self) -> list[dict]:
        """사용 가능한 도구 목록을 반환합니다."""
        tools = asyncio.get_event_loop().run_until_complete(self._list_tools())
        return [
            {
                "name":        t.name,
                "description": t.description,
                "schema":      t.inputSchema,
            }
            for t in tools
        ]

    def call_tool(self, tool_name: str, arguments: dict) -> list[dict]:
        """
        도구를 호출하고 파싱된 결과를 반환합니다.

        Args:
            tool_name: 도구 이름 (예: "search_confluence")
            arguments: 도구에 전달할 인자 dict

        Returns:
            파싱된 결과 list. 각 항목은 도구가 반환한 JSON을 dict로 변환한 것.
            에러 발생 시 {"error": True, "message": "..."} 형태로 반환.
        """
        raw: list[TextContent] = asyncio.get_event_loop().run_until_complete(
            self._call_tool(tool_name, arguments)
        )
        return [self._parse_content(r) for r in raw]

    @staticmethod
    def _parse_content(content: TextContent) -> dict:
        """TextContent의 text 필드를 JSON으로 파싱합니다."""
        try:
            return json.loads(content.text)
        except (json.JSONDecodeError, AttributeError):
            return {"raw": content.text}


# ════════════════════════════════════════════════════════
# 서브프로세스 클라이언트 (프로덕션용 — 참고용)
# ════════════════════════════════════════════════════════

class SubprocessMCPClient:
    """
    MCP Server를 별도 프로세스로 실행하고 stdio JSON-RPC로 통신합니다.

    [실제 사용 방법]
        client = SubprocessMCPClient(["python", "mcp/server.py"])
        client.connect()
        results = client.call_tool("search_confluence", {"query": "연차"})
        client.disconnect()

    [언제 사용하나?]
    - 서버를 독립 컨테이너로 배포할 때
    - 여러 MCP 서버를 병렬로 연결할 때
    - 서버 충돌이 에이전트에 영향을 주면 안 될 때

    ⚠️  이 클라이언트는 아키텍처 참고용입니다.
        실제 subprocess 통신은 mcp 라이브러리의
        ClientSession을 사용하는 것을 권장합니다:

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        server_params = StdioServerParameters(
            command="python",
            args=["mcp/server.py"],
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                result = await session.call_tool("search_confluence", {"query": "연차"})
    """

    def __init__(self, server_command: list[str]):
        self.server_command = server_command
        self._process = None

    def connect(self):
        """서버 프로세스를 시작합니다."""
        import subprocess
        self._process = subprocess.Popen(
            self.server_command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def disconnect(self):
        """서버 프로세스를 종료합니다."""
        if self._process:
            self._process.terminate()


# ════════════════════════════════════════════════════════
# LangGraph Retrieve 노드용 동기 래퍼
# ════════════════════════════════════════════════════════

class MCPToolRunner:
    """
    LangGraph 노드(동기 함수)에서 MCP 도구를 편리하게 실행하는 래퍼.

    LangGraph 노드는 기본적으로 동기 함수입니다.
    비동기 MCP 도구를 동기 컨텍스트에서 실행하려면
    이 클래스를 사용하세요.

    [사용 예 — Retrieve 노드 안에서]
        runner = MCPToolRunner()

        # 단일 도구 호출
        result = runner.run("search_confluence", {"query": "연차 정책"})

        # 여러 도구 병렬 호출
        results = runner.run_parallel([
            ("search_confluence", {"query": "연차"}),
            ("web_search",        {"query": "한국 근로기준법 연차"}),
        ])
    """

    def __init__(self):
        self._client = InProcessMCPClient()
        self._loop   = self._get_or_create_loop()

    @staticmethod
    def _get_or_create_loop() -> asyncio.AbstractEventLoop:
        """기존 이벤트 루프를 재사용하거나 새로 생성합니다."""
        try:
            return asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

    def run(self, tool_name: str, arguments: dict) -> list[dict]:
        """단일 MCP 도구를 실행합니다."""
        return self._client.call_tool(tool_name, arguments)

    def run_parallel(
        self,
        calls: list[tuple[str, dict]],
    ) -> dict[str, list[dict]]:
        """
        여러 MCP 도구를 병렬로 실행합니다.

        Args:
            calls: [(tool_name, arguments), ...] 리스트

        Returns:
            {tool_name: results} 딕셔너리
        """
        async def _gather():
            from mcp_local.mcp_server import call_tool
            tasks = [
                call_tool(name, args)
                for name, args in calls
            ]
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            return {
                calls[i][0]: (
                    [InProcessMCPClient._parse_content(r) for r in result]
                    if not isinstance(result, Exception)
                    else [{"error": True, "message": str(result)}]
                )
                for i, result in enumerate(raw_results)
            }

        return self._loop.run_until_complete(_gather())

    def list_available_tools(self) -> list[str]:
        """사용 가능한 도구 이름 목록을 반환합니다."""
        return [t["name"] for t in self._client.list_tools()]
