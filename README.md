# project-agent-tutor

LangGraph 기반 RAG 에이전트 튜터 프로젝트. 사용자 질문을 계획(Plan) → 검색(Retrieve) → 추론(Reason) → 답변(Answer) → 스킬 최적화(SkillOpt) 파이프라인으로 처리한다.

## 아키텍처 개요

```
main.py
  └─→ agent/graph.py  (LangGraph StateGraph)
        ├─→ agent/state.py     (AgentState 공유 상태)
        └─→ agent/nodes.py     (5개 노드 함수)
              ├─→ rag/ingest.py      (문서 벡터화)
              ├─→ rag/retriever.py   (하이브리드 검색)
              └─→ mcp_local/mcp_client.py  (외부 도구 호출)
                    └─→ mcp_local/mcp_server.py (MCP 도구 서버)

실행 흐름:
START → plan → retrieve → reason → answer → skillopt → [score ≥ 0.7 → END]
                                                       └─ [score < 0.7, retry < 2 → plan]
```

---

## agent/

### agent/state.py

| 항목 | 내용 |
|------|------|
| **개념** | TypedDict + LangGraph Annotated Reducer |
| **역할** | 모든 노드가 공유하는 `AgentState` 정의. 필드마다 병합 규칙(Reducer)을 지정해 노드 반환값을 자동 병합한다. |
| **파일** | `agent/state.py` |

**핵심 클래스/함수:**

| 이름 | 설명 |
|------|------|
| `AgentState` | 에이전트 전체 상태 TypedDict (query, sub_queries, rag_results, context, answer, messages, skill_doc, score, retry_count, error) |
| `keep_best_score()` | score 필드 Reducer — 항상 높은 점수만 유지 |
| `merge_docs_deduplicated()` | rag_results Reducer — content 해시 기반 중복 제거 후 rrf_score 내림차순 정렬 |
| `update_skill_doc()` | skill_doc Reducer — 빈 문자열로 덮어쓰기 방지 |
| `RetrievedDoc` | RAG/MCP 검색 결과 타입 (content, source, doc_type, rrf_score, tool) |
| `PlanStep` | 서브 질문 타입 (query, rationale, priority) |
| `make_initial_state()` | 새 대화의 초기 상태 팩토리 함수 |

---

### agent/graph.py

| 항목 | 내용 |
|------|------|
| **개념** | LangGraph StateGraph 배선 + 조건부 엣지 |
| **역할** | 5개 노드를 연결해 그래프를 조립·컴파일한다. 멀티턴(SqliteSaver 체크포인트), Human-in-the-loop(interrupt_before) 실행 헬퍼를 제공한다. |
| **파일** | `agent/graph.py` |

**핵심 함수:**

| 이름 | 설명 |
|------|------|
| `build_graph(llm, checkpointed, interrupt_before, db_path)` | 그래프 빌드·컴파일. `checkpointed=True`면 `SqliteSaver`로 영속 체크포인트 연결 |
| `run_query(query)` | 단일 질문 실행 (체크포인트 없음) |
| `run_session(queries, thread_id)` | 멀티턴 실행 — 동일 `thread_id`로 대화 컨텍스트 유지 |
| `run_with_human_review(query)` | answer 노드 전에 사람 검토 후 재개 |

---

### agent/nodes.py

| 항목 | 내용 |
|------|------|
| **개념** | LangGraph 노드 함수 + LLM 추상화 레이어 |
| **역할** | 5개 노드 함수를 구현한다. `ANTHROPIC_API_KEY` 유무에 따라 `ChatAnthropic` 또는 `MockLLM`을 사용하며, `set_llm()`으로 런타임에 교체 가능하다. |
| **파일** | `agent/nodes.py` |

**핵심 함수/클래스:**

| 이름 | 설명 |
|------|------|
| `MockLLM` | API 키 없이 동작하는 테스트용 LLM (키워드 감지 → 구조화 응답) |
| `set_llm(llm)` | 모듈 수준 LLM 싱글턴 교체 (`ChatAnthropic` 주입 등) |
| `plan_node` | query + skill_doc → 서브 질문 목록(sub_queries) 생성 |
| `retrieve_node` | sub_queries → RAG 검색 + MCP 도구 병렬 실행 → rag_results |
| `reason_node` | rag_results → top-5 청크 선별 → context |
| `answer_node` | context → 최종 답변(answer) 생성 |
| `skillopt_node` | 품질 점수 평가 + score < 0.7이면 skill_doc 자동 개선 |
| `should_continue` | 조건부 엣지 라우터 — score/retry_count → `"pass"` 또는 `"retry"` |

---

### agent/skillopt.py

| 항목 | 내용 |
|------|------|
| **개념** | SkillOpt 논문(arXiv 2605.23904) 구현 — 텍스트 문서 기반 스킬 자동 최적화 |
| **역할** | LLM-as-judge로 답변을 평가하고, 점수가 낮으면 `skill_doc.md`에 편집(add/replace/delete)을 제안한다. Held-out 검증으로 과적합을 방지하고 수락된 편집만 영속화한다. |
| **파일** | `agent/skillopt.py` |

**핵심 클래스:**

| 이름 | 설명 |
|------|------|
| `SkillEvaluator` | LLM-as-judge 평가기 (relevance 0.4 + accuracy 0.3 + clarity 0.3) |
| `SkillEditor` | 편집 제안 생성 + Held-out 검증 (val_queries 3~5개로 delta ≥ 0.02만 수락) |
| `SkillDocStore` | `skill_doc.md`와 `skill_history.json` 영속화 |
| `SkillOptimizer` | 전체 사이클 조율 (`run_cycle()` 진입점) |
| `EvalResult` | 평가 결과 (score, relevance, accuracy, clarity, reason) |
| `EditProposal` | 편집 제안 (operation, content, target, reason, confidence) |
| `ValidationResult` | Held-out 검증 결과 (accepted, before_avg, after_avg, delta) |

---

## rag/

### rag/ingest.py

| 항목 | 내용 |
|------|------|
| **개념** | RAG 인제스트 파이프라인 |
| **역할** | `data/` 폴더의 txt/PDF 문서를 로드하고, 청킹 → 임베딩 → Chroma 벡터 DB 저장까지 전체 인제스트 과정을 처리한다. |
| **파일** | `rag/ingest.py` |

**핵심 클래스/함수:**

| 이름 | 설명 |
|------|------|
| `build_vectorstore(data_dir, persist_dir)` | 전체 파이프라인 진입점 (로드 → 청킹 → 임베딩 → 저장) |
| `load_documents(data_dir)` | 디렉토리의 .txt/.pdf 파일 전체 로드 |
| `chunk_documents(docs)` | `RecursiveCharacterTextSplitter` (512자, overlap 50자) 청킹 |
| `ChromaVectorStore` | Chroma 기반 벡터 스토어 래퍼 (유사도 검색, doc_type 필터, 통계) |
| `TextFileLoader` / `PDFFileLoader` | 파일 형식별 로더 (PDFLoader는 pypdf 사용) |

**기본 설정:** 임베딩 모델 `all-MiniLM-L6-v2`, Chroma DB 경로 `./chroma_db`

---

### rag/retriever.py

| 항목 | 내용 |
|------|------|
| **개념** | 하이브리드 검색 (Dense + Sparse) + Reciprocal Rank Fusion |
| **역할** | Chroma Dense 검색(가중치 0.7)과 BM25 Sparse 검색(가중치 0.3)을 RRF(k=60)로 통합한다. 한국어 형태소 분석(`kiwipiepy`)으로 명사·동사 등 내용어만 인덱싱한다. |
| **파일** | `rag/retriever.py` |

**핵심 클래스/함수:**

| 이름 | 설명 |
|------|------|
| `HybridRetriever` | Dense + Sparse + RRF 통합 검색기 |
| `HybridRetriever.retrieve(query, k)` | 단일 쿼리 하이브리드 검색 |
| `HybridRetriever.retrieve_multi_query(queries)` | 서브 쿼리 여러 개 처리 후 중복 제거 통합 |
| `RetrievedChunk` | 검색 결과 타입 (content, source, doc_type, dense/sparse/rrf 점수) |
| `format_context_for_llm(chunks)` | 검색 결과를 LLM 프롬프트 삽입용 문자열로 포매팅 |

---

## mcp_local/

### mcp_local/mcp_server.py

| 항목 | 내용 |
|------|------|
| **개념** | MCP(Model Context Protocol) 도구 서버 |
| **역할** | LLM 에이전트가 외부 시스템을 표준 인터페이스로 호출할 수 있도록 4개 도구를 제공한다. 환경변수 미설정 시 Mock 데이터로 자동 폴백한다. |
| **파일** | `mcp_local/mcp_server.py` |

**제공 도구:**

| 도구 | 설명 | 폴백 |
|------|------|------|
| `search_confluence` | Confluence REST API v2로 문서 검색 | `data/sample_docs/` txt 파일 |
| `read_pdf_file` | PDF/txt 파일 텍스트 추출 (페이지 범위, 키워드 필터) | — |
| `web_search` | Tavily 또는 DuckDuckGo 웹 검색 | Mock 결과 |
| `list_indexed_docs` | `data/sample_docs/` 문서 목록 조회 | — |

**환경변수:** `CONFLUENCE_URL`, `CONFLUENCE_EMAIL`, `CONFLUENCE_API_TOKEN`, `TAVILY_API_KEY`

---

### mcp_local/mcp_client.py

| 항목 | 내용 |
|------|------|
| **개념** | MCP 클라이언트 + 비동기 병렬 실행 래퍼 |
| **역할** | LangGraph의 동기 노드에서 비동기 MCP 도구를 호출할 수 있도록 브리지 역할을 한다. 개발용 인-프로세스 호출과 프로덕션용 subprocess 통신을 모두 지원한다. |
| **파일** | `mcp_local/mcp_client.py` |

**핵심 클래스:**

| 이름 | 설명 |
|------|------|
| `InProcessMCPClient` | 같은 프로세스에서 MCP 서버 함수를 직접 호출 (개발/테스트용) |
| `SubprocessMCPClient` | MCP 서버를 별도 프로세스로 실행, stdio JSON-RPC 통신 (프로덕션용 참고) |
| `MCPToolRunner` | `asyncio.gather`로 여러 MCP 도구를 병렬 실행하는 LangGraph용 래퍼 |
| `MCPToolRunner.run_parallel(calls)` | 도구 목록을 병렬 실행 후 결과 리스트 반환 |
