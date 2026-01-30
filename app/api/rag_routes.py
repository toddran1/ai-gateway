from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from typing import List
import uuid
import json

from app.core.logging import log_event
from app.schemas.rag import (
    RAGIngestRequest,
    RAGIngestResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGCitation,
    RAGDeleteRequest,
    RAGDeleteResponse,
    RAGResetResponse,
)
from app.rag.chunking import chunk_text
from app.rag.embeddings import embed_texts
from app.rag.store import VectorStore
from app.llm.ollama_provider import OllamaProvider
from app.schemas.chat import ChatRequest, ChatMessage
from app.core.errors import AppError

router = APIRouter(prefix="/v1/rag", tags=["RAG"])

store = VectorStore()
llm = OllamaProvider()


@router.post(
    "/ingest",
    response_model=RAGIngestResponse,
    summary="Ingest documents into the RAG index",
    description="Chunks, embeds, and stores documents in the vector database. Supports safe replacement by doc_id."
)
async def ingest(req: RAGIngestRequest, request: Request):
    request_id = getattr(request.state, "request_id", None)

    replaced_docs = 0
    all_chunks: List[str] = []
    all_ids: List[str] = []
    all_meta: List[dict] = []

    if req.replace_existing:
        for doc in req.docs:
            if doc.id:
                store.delete_by_doc_id(doc.id)
                replaced_docs += 1

    for doc in req.docs:
        doc_id = doc.id or str(uuid.uuid4())
        chunks = chunk_text(doc.text, chunk_size=req.chunk_size, overlap=req.overlap)

        for i, ch in enumerate(chunks):
            all_chunks.append(ch)
            all_ids.append(f"{doc_id}::chunk::{i}")

            meta = dict(doc.metadata)
            meta.update({"doc_id": doc_id, "chunk_index": i})
            all_meta.append(meta)

    embeddings = await embed_texts(all_chunks)
    store.upsert(ids=all_ids, embeddings=embeddings, documents=all_chunks, metadatas=all_meta)

    log_event(
        level="info",
        message="rag_ingest",
        request_id=request_id,
        chunks=len(all_chunks),
        replace_existing=req.replace_existing,
        replaced_docs=replaced_docs,
    )
    return RAGIngestResponse(ingested_chunks=len(all_chunks), replaced_docs=replaced_docs)


@router.post(
    "/delete",
    response_model=RAGDeleteResponse,
    summary="Delete a document from the RAG index",
    description="Deletes all chunks associated with a given doc_id."
)
async def delete_doc(req: RAGDeleteRequest, request: Request):
    request_id = getattr(request.state, "request_id", None)

    store.delete_by_doc_id(req.doc_id)

    log_event(level="info", message="rag_delete", request_id=request_id, doc_id=req.doc_id)
    return RAGDeleteResponse(deleted_doc_id=req.doc_id)


@router.post(
    "/reset",
    response_model=RAGResetResponse,
    summary="Reset the RAG index (dev only)",
    description="Deletes and recreates the entire vector collection."
)
async def reset(request: Request):
    request_id = getattr(request.state, "request_id", None)

    store.reset_collection()

    log_event(level="warning", message="rag_reset", request_id=request_id)
    return RAGResetResponse(ok=True)


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="Query RAG (non-streaming)",
    description="Retrieves relevant chunks and returns a grounded answer with citations."
)
async def query(req: RAGQueryRequest, request: Request):
    request_id = getattr(request.state, "request_id", None)

    q_emb = (await embed_texts([req.question]))[0]
    results = store.query(query_embedding=q_emb, top_k=req.top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    citations: List[RAGCitation] = []
    context_blocks: List[str] = []

    for ch, meta, dist in zip(docs, metas, dists):
        citations.append(RAGCitation(chunk=ch, metadata=meta or {}, distance=float(dist)))
        context_blocks.append(f"- {ch}")

    context = "\n".join(context_blocks)

    system = (
        "You are a helpful assistant. Answer the user's question using ONLY the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"CONTEXT:\n{context}\n"
    )

    chat_req = ChatRequest(
        model=req.model,
        temperature=req.temperature,
        messages=[
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=req.question),
        ],
    )

    llm_resp = await llm.chat(chat_req, request_id=request_id)

    log_event(level="info", message="rag_query", request_id=request_id, top_k=req.top_k)
    return RAGQueryResponse(answer=llm_resp.output_text, citations=citations)


@router.post(
    "/query/stream",
    summary="Query RAG with streaming response (SSE)",
    description=(
        "Streams a RAG answer over Server-Sent Events. "
        "Citations are emitted first, followed by token deltas, then a done event."
    )
)
async def query_stream(req: RAGQueryRequest, request: Request):
    """
    SSE streaming RAG:
      - retrieve top_k chunks
      - emit citations once
      - stream answer tokens as delta events
    """
    request_id = getattr(request.state, "request_id", None)

    async def event_stream():
        try:
            # 1) Retrieve
            q_emb = (await embed_texts([req.question]))[0]
            results = store.query(query_embedding=q_emb, top_k=req.top_k)

            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]

            citations: List[dict] = []
            context_blocks: List[str] = []

            for ch, meta, dist in zip(docs, metas, dists):
                citations.append(
                    {
                        "chunk": ch,
                        "metadata": meta or {},
                        "distance": float(dist),
                    }
                )
                context_blocks.append(f"- {ch}")

            context = "\n".join(context_blocks)

            log_event(level="info", message="rag_query_stream", request_id=request_id, top_k=req.top_k)

            # 2) Emit start + citations first
            yield "data: " + json.dumps({"type": "start", "request_id": request_id}) + "\n\n"
            yield "data: " + json.dumps({"type": "citations", "citations": citations}) + "\n\n"

            # 3) Stream generation from Ollama
            system = (
                "You are a helpful assistant. Answer the user's question using ONLY the context below. "
                "If the answer is not in the context, say you don't know.\n\n"
                f"CONTEXT:\n{context}\n"
            )

            chat_req = ChatRequest(
                model=req.model,
                temperature=req.temperature,
                messages=[
                    ChatMessage(role="system", content=system),
                    ChatMessage(role="user", content=req.question),
                ],
            )

            async for delta in llm.chat_stream(chat_req, request_id=request_id):
                yield "data: " + json.dumps({"type": "delta", "text": delta}) + "\n\n"

            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

        except AppError as e:
            log_event(level="error", message="rag_stream_app_error", request_id=request_id, code=e.code)
            yield "data: " + json.dumps({"type": "error", "code": e.code, "message": e.message}) + "\n\n"
        except Exception as e:
            log_event(level="error", message="rag_stream_error", request_id=request_id, error=str(e))
            yield "data: " + json.dumps({"type": "error", "code": "RAG_STREAM_FAILED", "message": "rag stream failed"}) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
