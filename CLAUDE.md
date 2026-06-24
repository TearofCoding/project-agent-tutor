# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# 대화형 REPL 실행 (기본)
python main.py

# 단일 질문
python main.py --query "연차 휴가 신청 방법이 어떻게 되나요?"

# 벡터 DB 재구축 (data/sample_docs/ 문서 변경 후)
python main.py --reindex

# 스킬 문서 진화 이력 출력
python main.py --history

# 5개 샘플 질문 자동 실행 (비대화형 데모)
python main.py --demo

# FastAPI 서버 실행 (개발)
uvicorn api.app:app --reload --host 0.0.0.0 --port 8000

# 개별 테스트 실행
python tests/test_rag.py
python tests/test_graph.py
python tests/test_state.py
python tests/test_mcp.py
python tests/test_skillopt.py
```

패키지 관리는 `uv`를 사용한다. 의존성 추가 시 `pyproject.toml`에 선언하고 `uv sync` 실행.

## 환경 변수

`.env` 파일(`.env.example` 참고):
- `ANTHROPIC_API_KEY` — 미설정 시 `MockLLM`으로 자동 폴백 (테스트 가능)
- `TAVILY_API_KEY` — 웹 검색 툴용. 미설정 시 DuckDuckGo → 목 데이터 순으로 폴백
- `CONFLUENCE_URL`, `CONFLUENCE_EMAIL`, `CONFLUENCE_API_TOKEN` — Confluence 연동 시

## 아키텍처

### 전체 흐름

```
main.py  →  agent/graph.py (LangGraph)  →  5개 노드 (agent/nodes.py)
                ↕ State
          agent/state.py (AgentState TypedDict)
```

쿼리는 LangGraph 그래프를 통해 다음 순서로 처리된다:

```
START → plan → retrieve → reason → answer → skillopt → [조건부]
                                                          ├─ score ≥ 0.7 → END
                                                          └─ score < 0.7 (retry < 2) → plan
```

### 핵심 모듈

**`agent/state.py`** — `AgentState` TypedDict 정의. 필드마다 LangGraph Reducer가 지정되어 있어 병합 방식이 다르다:
- 일반 필드: last-write-wins
- `messages`: `operator.add` (누적)
- `rag_results`: `merge_docs_deduplicated` (content 해시 기반 중복 제거)
- `score`: `keep_best_score` (최댓값 유지)
- `skill_doc`: `update_skill_doc` (빈 문자열로 덮어쓰기 방지)

**`agent/nodes.py`** — 5개 노드 구현. 모든 노드 시그니처는 `(state: AgentState) -> dict`. LLM은 모듈 수준 싱글턴(`_llm`)으로 관리되며 `set_llm()` 한 줄로 교체 가능. `ANTHROPIC_API_KEY` 유무에 따라 `main.py`의 `build_llm()`이 `ChatAnthropic` 또는 `MockLLM`을 반환한다.

**`agent/graph.py`** — `build_graph(llm, checkpointed, interrupt_before, db_path)`로 그래프를 조립·컴파일. `checkpointed=True`이면 `SqliteSaver(./checkpoints.db)`로 멀티턴 대화를 영속화한다.

**`agent/skillopt.py`** — SkillOpt 논문(arXiv 2605.23904) 구현. `skill_doc.md`를 외부 텍스트로 관리하며, 매 사이클마다 LLM-as-judge 평가 → add/delete/replace 편집 제안 → held-out 검증 → 수락/거절 흐름으로 문서를 자동 개선한다. 이력은 `skill_history.json`에 영속화된다.

**`rag/ingest.py`** — PDF(`pypdf`)·텍스트 파일 로드 → `RecursiveCharacterTextSplitter`(512자, overlap 50자) 청킹 → `HuggingFaceEmbeddings(all-MiniLM-L6-v2)` 임베딩 → `Chroma`(로컬 `./chroma_db`) 저장. `build_vectorstore(data_dir)`이 전체 파이프라인 진입점.

**`rag/retriever.py`** — `HybridRetriever`: Chroma Dense 검색(가중치 0.7) + `BM25Okapi` Sparse 검색(가중치 0.3)을 RRF(Reciprocal Rank Fusion, k=60)로 통합. 한국어 토크나이징은 `kiwipiepy` 형태소 분석기 사용(명사·동사·형용사·어근·외국어 품사 태그만 인덱싱). `retrieve_multi_query()`로 plan_node의 서브쿼리 여러 개를 한 번에 처리하고 중복을 제거한다.

**`mcp_local/mcp_server.py`** — MCP 도구 4개 구현: `search_confluence`, `read_pdf_file`, `web_search`, `list_indexed_docs`. 각 외부 의존성(Confluence API, Tavily 등)은 환경변수 미설정 시 목 데이터로 폴백.

**`mcp_local/mcp_client.py`** — `InProcessMCPClient`: 같은 프로세스에서 MCP 서버 함수를 직접 호출(개발/테스트용). `MCPToolRunner.run_parallel()`로 여러 도구를 `asyncio.gather`로 병렬 실행.

### FastAPI 레이어 (`api/`)

CLI 외에 HTTP API로도 에이전트를 사용할 수 있다. 기존 `agent/`, `rag/`, `mcp_local/` 코드는 수정 없이 재사용한다.

```
api/
├── app.py           — FastAPI 앱 + lifespan (LLM·Graph·SkillOpt 1회 초기화)
├── dependencies.py  — get_graph(), get_optimizer(), get_skill_doc() DI 함수
├── errors.py        — AgentError(500), AgentNotReadyError(503) + exception handler
├── routers/
│   ├── ask.py       — POST /api/ask      (단일 질문)
│   ├── session.py   — POST /api/session  (멀티턴)
│   └── health.py    — GET  /health
└── schemas/
    ├── request.py   — QueryRequest, SessionRequest
    └── response.py  — AgentResponse, SessionResponse, HealthResponse
```

- **비동기 처리**: 동기 `graph.invoke()`는 `asyncio.run_in_executor`로 이벤트 루프 블로킹을 방지한다.
- **DI**: `app.state`에 저장된 그래프·옵티마이저를 `Depends()`로 라우터에 주입한다.
- **에러 핸들링**: 그래프 실행 오류 → `AgentError` → JSON `{"detail": ..., "type": "agent_error"}` (HTTP 500). 입력 누락 → FastAPI 기본 422.
- **Swagger UI**: 서버 기동 후 `http://localhost:8000/docs` 에서 확인 가능.

### LLM 교체

```python
from agent.nodes import set_llm
from langchain_anthropic import ChatAnthropic
set_llm(ChatAnthropic(model="claude-sonnet-4-6"))
```

또는 `main.py`의 `build_graph(llm=...)` 인자로 전달해도 된다.

### skill_doc.md

`skill_doc.md`는 에이전트가 쿼리를 처리하는 방식을 안내하는 런타임 전략 문서다. `skillopt_node`가 매 사이클 자동으로 업데이트하며, 사람이 직접 편집해도 된다. 벡터 DB(`./chroma_db`)와 달리 소스 컨트롤에 포함시켜 진화 이력을 관리하는 것을 권장한다.
