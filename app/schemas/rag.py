from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional


class IngestDoc(BaseModel):
    id: Optional[str] = None
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RAGIngestRequest(BaseModel):
    docs: List[IngestDoc]
    chunk_size: int = 800
    overlap: int = 120

    # ✅ If true, we delete existing chunks for each provided doc.id before ingesting
    # NOTE: requires doc.id to be present for those docs
    replace_existing: bool = False


class RAGIngestResponse(BaseModel):
    ingested_chunks: int
    replaced_docs: int = 0


class RAGDeleteRequest(BaseModel):
    doc_id: str


class RAGDeleteResponse(BaseModel):
    deleted_doc_id: str


class RAGResetResponse(BaseModel):
    ok: bool


class RAGQueryRequest(BaseModel):
    question: str
    top_k: int = 4
    model: str = "qwen2.5"
    temperature: float = 0.2


class RAGCitation(BaseModel):
    chunk: str
    metadata: Dict[str, Any]
    distance: float


class RAGQueryResponse(BaseModel):
    answer: str
    citations: List[RAGCitation]
