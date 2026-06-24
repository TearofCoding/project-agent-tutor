"""
rag/retriever.py
────────────────
Dense(벡터) 검색 + Sparse(BM25 키워드) 검색을 결합한
하이브리드 검색 모듈입니다.

[왜 하이브리드인가?]
- Dense만 사용: "KR2.1 달성률" 같은 정확한 코드/숫자 검색에 취약
- Sparse만 사용: 동의어·문맥 이해 불가 ("휴가" ≠ "연차" 인식 못함)
- Hybrid: 두 방식의 결과를 RRF(Reciprocal Rank Fusion)로 병합
"""

from typing import List, Optional
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

# 같은 패키지 내에서 임포트
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.ingest import Document, ChromaVectorStore


# ─────────────────────────────────────────────
# 검색 결과 데이터 클래스
# ─────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """검색 결과를 담는 구조체. 에이전트 노드들이 이 타입을 소비합니다."""
    content: str
    source: str
    doc_type: str
    chunk_index: int
    dense_score: float    # 벡터 유사도 (0~1)
    sparse_score: float   # BM25 점수 (정규화, 0~1)
    rrf_score: float      # 최종 RRF 통합 점수
    similarity_score: float = 0.0

    def to_context_str(self) -> str:
        """에이전트 프롬프트에 삽입할 형식으로 변환."""
        return (
            f"[출처: {os.path.basename(self.source)} | "
            f"타입: {self.doc_type} | 관련도: {self.rrf_score:.3f}]\n"
            f"{self.content}"
        )


# ─────────────────────────────────────────────
# 하이브리드 리트리버
# ─────────────────────────────────────────────

class HybridRetriever:
    """
    Dense + Sparse 하이브리드 검색기.

    사용 예시:
        retriever = HybridRetriever(vectorstore)
        results = retriever.retrieve("연차 휴가 정책", k=5)
        for r in results:
            print(r.to_context_str())
    """

    def __init__(
        self,
        vectorstore: ChromaVectorStore,
        rrf_k: int = 60,              # RRF 상수 (보통 60 사용)
        dense_weight: float = 0.7,    # Dense 검색 가중치
        sparse_weight: float = 0.3,   # Sparse 검색 가중치
    ):
        self.vectorstore = vectorstore
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

        from kiwipiepy import Kiwi
        self._kiwi = Kiwi()

        # BM25 인덱스 빌드
        print("BM25 인덱스 구축 중...")
        self._build_bm25_index()
        print(f"  BM25 인덱스 완료 ({len(self.vectorstore.documents)}개 문서)")

    def _build_bm25_index(self):
        """모든 청크 텍스트로 BM25 인덱스를 빌드합니다."""
        # kiwipiepy 형태소 분석기로 토크나이징 (_tokenize 참고)
        tokenized_corpus = [
            self._tokenize(doc.page_content)
            for doc in self.vectorstore.documents
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

    # 내용어 품사 태그: 명사·동사·형용사·어근·외국어만 BM25 인덱싱
    _CONTENT_TAGS = {"NNG", "NNP", "NNB", "VV", "VA", "XR", "SL", "SH"}

    def _tokenize(self, text: str) -> List[str]:
        """kiwipiepy 형태소 분석기로 내용어만 추출한다."""
        tokens = [t.form for t in self._kiwi.tokenize(text)
                  if t.tag in self._CONTENT_TAGS]
        return [t for t in tokens if len(t) > 1]

    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_doc_type: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        하이브리드 검색 실행.

        Args:
            query: 검색 쿼리
            k: 반환할 결과 수
            filter_doc_type: 특정 문서 타입만 검색 (None이면 전체)

        Returns:
            RRF 점수 순으로 정렬된 RetrievedChunk 리스트
        """
        # ── 1. Dense 검색 (벡터 유사도) ──────────────────
        dense_results = self.vectorstore.similarity_search(
            query, k=k * 2,  # RRF 병합을 위해 더 많이 가져옴
            filter_doc_type=filter_doc_type
        )
        # {doc_content → (rank, score)} 맵핑
        dense_map: dict = {}
        for rank, doc in enumerate(dense_results):
            key = doc.page_content
            dense_map[key] = {
                "rank": rank,
                "score": doc.metadata.get("similarity_score", 0.0),
                "doc": doc,
            }

        # ── 2. Sparse 검색 (BM25 키워드) ─────────────────
        query_tokens = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)

        # 점수 정규화 (0~1)
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
        normalized_bm25 = [s / max_bm25 for s in bm25_scores]

        # 상위 k*2개 인덱스 추출
        top_sparse_indices = sorted(
            range(len(normalized_bm25)),
            key=lambda i: normalized_bm25[i],
            reverse=True
        )[:k * 2]

        sparse_map: dict = {}
        for rank, idx in enumerate(top_sparse_indices):
            doc = self.vectorstore.documents[idx]
            # 문서 타입 필터 적용
            if filter_doc_type and doc.metadata.get("doc_type") != filter_doc_type:
                continue
            sparse_map[doc.page_content] = {
                "rank": rank,
                "score": normalized_bm25[idx],
                "doc": doc,
            }

        # ── 3. RRF 통합 ───────────────────────────────────
        # RRF 공식: score = Σ( weight / (k + rank) )
        all_keys = set(dense_map.keys()) | set(sparse_map.keys())
        rrf_scores: dict = {}

        for key in all_keys:
            dense_rrf = 0.0
            sparse_rrf = 0.0

            if key in dense_map:
                r = dense_map[key]["rank"]
                dense_rrf = self.dense_weight / (self.rrf_k + r)

            if key in sparse_map:
                r = sparse_map[key]["rank"]
                sparse_rrf = self.sparse_weight / (self.rrf_k + r)

            rrf_scores[key] = {
                "rrf": dense_rrf + sparse_rrf,
                "dense": dense_map.get(key, {}).get("score", 0.0),
                "sparse": sparse_map.get(key, {}).get("score", 0.0),
                "doc": (dense_map.get(key) or sparse_map.get(key))["doc"],
            }

        # ── 4. 정렬 & 결과 생성 ──────────────────────────
        sorted_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1]["rrf"],
            reverse=True
        )[:k]

        chunks: List[RetrievedChunk] = []
        for content, info in sorted_results:
            doc = info["doc"]
            chunks.append(RetrievedChunk(
                content=content,
                source=doc.metadata.get("source", "unknown"),
                doc_type=doc.metadata.get("doc_type", "general"),
                chunk_index=doc.metadata.get("chunk_index", 0),
                dense_score=round(info["dense"], 4),
                sparse_score=round(info["sparse"], 4),
                rrf_score=round(info["rrf"], 6),
                similarity_score=round(info["dense"], 4),
            ))

        return chunks

    def retrieve_multi_query(
        self,
        queries: List[str],
        k_per_query: int = 3,
    ) -> List[RetrievedChunk]:
        """
        여러 서브 쿼리로 검색 후 중복 제거하여 통합 결과를 반환.
        LangGraph의 Retrieve 노드에서 호출합니다.

        Plan 노드가 ["연차 정책", "휴가 신청 방법"] 으로 분해하면
        이 메서드가 두 쿼리를 각각 검색 후 dedup합니다.
        """
        seen_contents: set = set()
        all_chunks: List[RetrievedChunk] = []

        for query in queries:
            results = self.retrieve(query, k=k_per_query)
            for chunk in results:
                # content 기반 중복 제거
                if chunk.content not in seen_contents:
                    seen_contents.add(chunk.content)
                    all_chunks.append(chunk)

        # RRF 점수 기준 재정렬
        all_chunks.sort(key=lambda c: c.rrf_score, reverse=True)
        return all_chunks


# ─────────────────────────────────────────────
# 검색 결과 포매터 (에이전트 프롬프트용)
# ─────────────────────────────────────────────

def format_context_for_llm(chunks: List[RetrievedChunk], max_chars: int = 3000) -> str:
    """
    검색된 청크들을 LLM 프롬프트에 삽입할 컨텍스트 문자열로 조립합니다.
    max_chars를 초과하면 관련도 낮은 것부터 잘라냅니다.
    """
    lines = ["=== 검색된 관련 문서 ===\n"]
    total_chars = 0

    for i, chunk in enumerate(chunks, 1):
        entry = f"[{i}] {chunk.to_context_str()}\n\n"
        if total_chars + len(entry) > max_chars:
            lines.append(f"... (이하 {len(chunks) - i + 1}개 청크 생략)")
            break
        lines.append(entry)
        total_chars += len(entry)

    return "".join(lines)
