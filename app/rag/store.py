from __future__ import annotations

from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import settings


class VectorStore:
    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=settings.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.rag_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        *,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def query(
        self,
        *,
        query_embedding: List[float],
        top_k: int = 4,
    ) -> Dict[str, Any]:
        return self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

    def delete_by_doc_id(self, doc_id: str) -> None:
        # We store doc_id in metadata at ingest time
        self._collection.delete(where={"doc_id": doc_id})

    def reset_collection(self) -> None:
        # Delete and recreate the collection (dev-only convenience)
        self._client.delete_collection(name=settings.rag_collection)
        self._collection = self._client.get_or_create_collection(
            name=settings.rag_collection,
            metadata={"hnsw:space": "cosine"},
        )
