"""
tests/test_rag.py
─────────────────
RAG 파이프라인 전체를 실행해보는 테스트 스크립트입니다.
python tests/test_rag.py 로 바로 실행하세요.

테스트 항목:
  1. 문서 로드 & 청킹 검증
  2. 벡터 스토어 구축 확인
  3. Dense 단독 검색 결과
  4. 하이브리드 검색 결과
  5. 멀티 쿼리 검색 (Plan 노드 시뮬레이션)
  6. 문서 타입 필터 검색
"""

import sys
import os

# 프로젝트 루트를 경로에 추가
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rag.ingest import build_vectorstore, load_documents, chunk_documents
from rag.retriever import HybridRetriever, format_context_for_llm

DATA_DIR = os.path.join(ROOT, "data", "sample_docs")


def separator(title: str):
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print('─' * 50)


# ── 테스트 1: 벡터 스토어 구축 ──────────────────────

separator("테스트 1: 문서 로드 & 벡터 스토어 구축")

vectorstore = build_vectorstore(DATA_DIR, chunk_size=400, chunk_overlap=40)
stats = vectorstore.get_stats()
assert stats["total_chunks"] > 0, "청크가 생성되지 않았습니다!"
print(f"\n✅ 벡터 스토어 구축 성공")
print(f"   청크 수: {stats['total_chunks']}")
print(f"   문서 타입별: {stats['doc_types']}")


# ── 테스트 2: 하이브리드 리트리버 초기화 ─────────────

separator("테스트 2: 하이브리드 리트리버 초기화")

retriever = HybridRetriever(
    vectorstore,
    dense_weight=0.7,
    sparse_weight=0.3,
)
print("✅ 리트리버 초기화 성공")


# ── 테스트 3: Dense 단독 검색 ──────────────────────

separator("테스트 3: Dense 단독 검색 (벡터 유사도)")

query_dense = "신입 개발자 환경 설정"
dense_results = vectorstore.similarity_search(query_dense, k=3)
print(f"쿼리: '{query_dense}'")
print(f"결과 {len(dense_results)}개:")
for i, doc in enumerate(dense_results, 1):
    score = doc.metadata.get("similarity_score", 0)
    preview = doc.page_content[:80].replace("\n", " ")
    print(f"  [{i}] 유사도={score:.4f} | {preview}...")

assert len(dense_results) > 0, "Dense 검색 결과가 없습니다!"
print("✅ Dense 검색 성공")


# ── 테스트 4: 하이브리드 검색 ─────────────────────

separator("테스트 4: 하이브리드 검색 (Dense + BM25)")

query_hybrid = "연차 휴가 신청 방법"
hybrid_results = retriever.retrieve(query_hybrid, k=4)
print(f"쿼리: '{query_hybrid}'")
print(f"결과 {len(hybrid_results)}개:")
for i, chunk in enumerate(hybrid_results, 1):
    print(
        f"  [{i}] RRF={chunk.rrf_score:.5f} | "
        f"Dense={chunk.dense_score:.4f} | "
        f"BM25={chunk.sparse_score:.4f} | "
        f"타입={chunk.doc_type}"
    )
    preview = chunk.content[:80].replace("\n", " ")
    print(f"       {preview}...")

assert len(hybrid_results) > 0, "하이브리드 검색 결과가 없습니다!"
print("✅ 하이브리드 검색 성공")


# ── 테스트 5: 멀티 쿼리 검색 (Plan 노드 시뮬레이션) ──

separator("테스트 5: 멀티 쿼리 검색 (LangGraph Plan 노드 시뮬레이션)")

# 실제 Plan 노드가 "우리 회사 휴가 정책"을 이렇게 분해한다고 가정
sub_queries = [
    "연차 일수는 몇 일인가",
    "반차 신청 절차",
    "재택근무 규정",
]

multi_results = retriever.retrieve_multi_query(sub_queries, k_per_query=2)
print(f"서브 쿼리 {len(sub_queries)}개 → 통합 결과 {len(multi_results)}개 (중복 제거 완료)")
for i, chunk in enumerate(multi_results, 1):
    preview = chunk.content[:70].replace("\n", " ")
    print(f"  [{i}] RRF={chunk.rrf_score:.5f} | {preview}...")

assert len(multi_results) > 0, "멀티 쿼리 검색 결과가 없습니다!"
print("✅ 멀티 쿼리 검색 성공")


# ── 테스트 6: 문서 타입 필터 ─────────────────────

separator("테스트 6: 문서 타입 필터 (doc_type='dev_guideline')")

query_filtered = "PR 머지 조건"
filtered_results = retriever.retrieve(
    query_filtered,
    k=3,
    filter_doc_type="dev_guideline"  # 개발 가이드라인만 검색
)
print(f"쿼리: '{query_filtered}' (dev_guideline 필터)")
print(f"결과 {len(filtered_results)}개:")
for i, chunk in enumerate(filtered_results, 1):
    preview = chunk.content[:80].replace("\n", " ")
    print(f"  [{i}] 타입={chunk.doc_type} | {preview}...")
    assert chunk.doc_type == "dev_guideline", f"필터가 작동하지 않습니다! doc_type={chunk.doc_type}"

print("✅ 문서 타입 필터 성공")


# ── 테스트 7: LLM 프롬프트용 컨텍스트 포매팅 ─────────

separator("테스트 7: LLM 프롬프트용 컨텍스트 포매팅")

context_str = format_context_for_llm(hybrid_results, max_chars=1500)
print("생성된 컨텍스트 문자열 (1500자 제한):")
print(context_str[:600] + "\n... (이하 생략)")
assert "출처" in context_str, "출처 정보가 없습니다!"
print("✅ 컨텍스트 포매팅 성공")


# ── 최종 요약 ─────────────────────────────────

separator("✅ 모든 테스트 통과!")
print("""
다음 단계 체크리스트:
  [ ] ANTHROPIC_API_KEY를 .env에 설정
  [ ] SimpleEmbedder → AnthropicEmbeddings 교체 (rag/ingest.py 3번 섹션 참고)
  [ ] InMemoryVectorStore → Chroma 교체 (pip install chromadb)
  [ ] 실제 문서를 data/sample_docs/ 에 추가
  [ ] 2주차: MCP Server 구축 시작!
""")
