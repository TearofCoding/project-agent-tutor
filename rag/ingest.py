"""
rag/ingest.py
─────────────
문서를 수집(load) → 청킹(chunk) → 임베딩(embed) → 벡터 DB 저장까지
담당하는 모듈입니다.

[LangChain 경험자를 위한 주요 변경점]
- TextSplitter: CharacterTextSplitter → RecursiveCharacterTextSplitter
  (문단 → 문장 → 단어 순서로 자연스럽게 분할)
- 임베딩: 실제 배포 시 AnthropicEmbeddings 교체 가이드 포함
- 메타데이터: source, chunk_index, doc_type을 모든 청크에 부착
"""

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


# ─────────────────────────────────────────────
# 데이터 클래스
# ─────────────────────────────────────────────

@dataclass
class Document:
    """청킹 전후 모두 사용하는 문서 단위."""
    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self):
        preview = self.page_content[:60].replace("\n", " ")
        return f"Document(source={self.metadata.get('source', '?')!r}, preview={preview!r}...)"


# ─────────────────────────────────────────────
# 1. 문서 로더
# ─────────────────────────────────────────────

def _detect_doc_type(text: str, filename: str = "") -> str:
    """파일명과 내용으로 문서 타입을 분류한다."""
    name = filename.lower()
    # 파일명 우선 (텍스트 혼재 방지)
    if "python" in name:
        return "python_basics"
    if "langchain" in name or "langgraph" in name:
        return "langchain"
    if "ai" in name:
        return "ai_concepts"
    # 파일명 단서 없을 때 내용 기반 폴백
    if "리스트" in text or "딕셔너리" in text or "클래스" in text:
        return "python_basics"
    if "LangGraph" in text or "체인" in text:
        return "langchain"
    if "임베딩" in text or "벡터" in text or "청킹" in text:
        return "ai_concepts"
    return "general"


class TextFileLoader:
    """
    .txt 파일을 읽어 Document 리스트로 반환합니다.
    실제 프로젝트에서는 아래 로더로 교체하세요:
      - PDF   : langchain_community.document_loaders.PyPDFLoader
      - Notion: langchain_community.document_loaders.NotionDBLoader
      - Confluence: langchain_community.document_loaders.ConfluenceLoader
    """

    def load(self, file_path: str) -> List[Document]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        text = path.read_text(encoding="utf-8")
        doc_type = _detect_doc_type(text, path.name)

        return [Document(
            page_content=text,
            metadata={
                "source": str(path),
                "filename": path.name,
                "doc_type": doc_type,
                "char_count": len(text),
            }
        )]


class PDFFileLoader:
    """
    .pdf 파일을 pypdf로 읽어 Document 리스트로 반환합니다.
    페이지별 텍스트를 추출해 하나의 Document로 합칩니다.
    """

    def load(self, file_path: str) -> List[Document]:
        from pypdf import PdfReader
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")

        reader = PdfReader(str(path))
        pages_text = []
        for i, page in enumerate(reader.pages):
            t = page.extract_text() or ""
            if t.strip():
                pages_text.append(f"[Page {i + 1}]\n{t}")

        text = "\n\n".join(pages_text) if pages_text else "(텍스트 없음)"
        doc_type = _detect_doc_type(text, path.name)

        return [Document(
            page_content=text,
            metadata={
                "source": str(path),
                "filename": path.name,
                "doc_type": doc_type,
                "char_count": len(text),
                "page_count": len(reader.pages),
            }
        )]


def load_documents(data_dir: str) -> List[Document]:
    """
    디렉토리 내 모든 .txt 및 .pdf 파일을 로드합니다.
    """
    txt_loader = TextFileLoader()
    pdf_loader = PDFFileLoader()
    all_docs: List[Document] = []

    for path in sorted(Path(data_dir).glob("**/*.txt")):
        docs = txt_loader.load(str(path))
        all_docs.extend(docs)
        print(f"  로드 완료 (txt): {path.name} ({docs[0].metadata['char_count']:,} chars)")

    for path in sorted(Path(data_dir).glob("**/*.pdf")):
        docs = pdf_loader.load(str(path))
        all_docs.extend(docs)
        print(f"  로드 완료 (pdf): {path.name} "
              f"({docs[0].metadata['char_count']:,} chars, {docs[0].metadata['page_count']}p)")

    print(f"\n총 {len(all_docs)}개 문서 로드 완료")
    return all_docs


# ─────────────────────────────────────────────
# 2. 청킹 (Chunking)
# ─────────────────────────────────────────────

def chunk_documents(
    docs: List[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> List[Document]:
    """
    RecursiveCharacterTextSplitter를 사용해 문서를 청크로 분할합니다.

    [왜 Recursive인가?]
    단순 CharacterTextSplitter는 고정 길이로 자르기 때문에
    문장/문단 경계를 무시합니다. Recursive는 우선순위에 따라:
      1. \\n\\n (문단 경계) → 2. \\n (줄바꿈) → 3. "." → 4. " "
    순서로 분할을 시도해 의미 단위를 보존합니다.

    [청크 사이즈 가이드]
    - 기업 내부 문서 (정책, 가이드): 400~600 토큰 권장
    - 코드/기술 문서: 200~400 토큰 (코드 블록 단위)
    - 논문/보고서: 800~1200 토큰 (섹션 단위)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", "!", "?", " ", ""],
        length_function=len,          # 토큰 기반으로 바꾸려면 tiktoken 사용
        is_separator_regex=False,
    )

    chunks: List[Document] = []

    for doc in docs:
        raw_chunks = splitter.split_text(doc.page_content)

        for i, chunk_text in enumerate(raw_chunks):
            # 너무 짧은 청크는 노이즈이므로 제거
            if len(chunk_text.strip()) < 20:
                continue

            chunks.append(Document(
                page_content=chunk_text.strip(),
                metadata={
                    **doc.metadata,           # 원본 메타데이터 상속
                    "chunk_index": i,
                    "chunk_total": len(raw_chunks),
                    "chunk_char_count": len(chunk_text),
                }
            ))

    print(f"\n청킹 완료: {len(docs)}개 문서 → {len(chunks)}개 청크")
    print(f"평균 청크 크기: {sum(len(c.page_content) for c in chunks) // len(chunks):,} chars")
    return chunks


# ─────────────────────────────────────────────
# 3. 임베딩 & 벡터 스토어 (Chroma)
# ─────────────────────────────────────────────

class ChromaVectorStore:
    """
    Chroma 기반 영속성 벡터 스토어.
    - 영속성: 서버 재시작 후에도 persist_directory에 데이터 유지
    - HNSW 인덱스: 수백만 벡터에서도 빠른 코사인 유사도 검색
    - 메타데이터 필터: doc_type 기준 필터링 지원
    - documents: BM25 인덱스용 로컬 복사본 (HybridRetriever 호환)
    """

    COLLECTION_NAME = "enterprise_docs"

    def __init__(self, embedder, persist_directory: str = "./chroma_db"):
        self.embedder = embedder
        self.persist_directory = persist_directory
        self.documents: List[Document] = []   # BM25용 로컬 복사본
        self._chroma: Optional[Chroma] = None

    def add_documents(self, docs: List[Document]) -> None:
        lc_docs = [
            LCDocument(page_content=d.page_content, metadata=d.metadata)
            for d in docs
        ]
        self._chroma = Chroma.from_documents(
            documents=lc_docs,
            embedding=self.embedder,
            persist_directory=self.persist_directory,
            collection_name=self.COLLECTION_NAME,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.documents = list(docs)
        print(f"벡터 스토어에 {len(docs)}개 청크 추가 (총 {len(self.documents)}개)")

    def similarity_search(
        self, query: str, k: int = 5, filter_doc_type: Optional[str] = None
    ) -> List[Document]:
        """코사인 유사도로 상위 k개 문서를 반환합니다."""
        where = {"doc_type": filter_doc_type} if filter_doc_type else None
        results = self._chroma.similarity_search_with_relevance_scores(
            query, k=k, filter=where
        )
        return [
            Document(
                page_content=lc_doc.page_content,
                metadata={**lc_doc.metadata, "similarity_score": round(score, 4)},
            )
            for lc_doc, score in results
        ]

    def get_stats(self) -> Dict[str, Any]:
        from collections import Counter
        type_counts = Counter(
            d.metadata.get("doc_type", "unknown") for d in self.documents
        )
        try:
            vector_dim = len(self.embedder.embed_query("test"))
        except Exception:
            vector_dim = 0
        return {
            "total_chunks": len(self.documents),
            "doc_types": dict(type_counts),
            "vector_dim": vector_dim,
        }


# ─────────────────────────────────────────────
# 5. 전체 파이프라인 진입점
# ─────────────────────────────────────────────

def build_vectorstore(
    data_dir: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    persist_directory: str = "./chroma_db",
) -> ChromaVectorStore:
    """
    문서 로드 → 청킹 → 임베딩 → 벡터 스토어 구축까지 한 번에 실행합니다.

    Returns:
        ChromaVectorStore: 검색 가능한 Chroma 벡터 스토어 인스턴스
    """
    print("=" * 50)
    print("RAG 파이프라인: 문서 수집 & 인제스트")
    print("=" * 50)

    # Step 1: 로드
    print("\n[Step 1] 문서 로드 중...")
    docs = load_documents(data_dir)

    # Step 2: 청킹
    print("\n[Step 2] 청킹 중...")
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Step 3: 임베딩 & 저장
    print("\n[Step 3] 임베딩 & 벡터 스토어 저장 중...")
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)
    embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = ChromaVectorStore(embedder, persist_directory=persist_directory)
    vectorstore.add_documents(chunks)

    # 통계 출력
    stats = vectorstore.get_stats()
    print(f"\n벡터 스토어 통계:")
    print(f"  총 청크: {stats['total_chunks']}개")
    print(f"  문서 타입: {stats['doc_types']}")
    print(f"  벡터 차원: {stats['vector_dim']}")

    return vectorstore
