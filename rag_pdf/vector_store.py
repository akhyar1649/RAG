from __future__ import annotations

from chromadb import PersistentClient

from rag_pdf.settings import CHROMA_DIR, COLLECTION_NAME


def get_collection(name: str | None = None, reset: bool = False):
    collection_name = name or COLLECTION_NAME
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = PersistentClient(path=str(CHROMA_DIR))

    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
