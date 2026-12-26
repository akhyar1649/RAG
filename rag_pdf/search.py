from __future__ import annotations

import argparse
import json
from typing import List

from rag_pdf.gemini_embedder import GeminiEmbedder
from rag_pdf.settings import SCORE_THRESHOLD_DEFAULT, TOP_K_DEFAULT
from rag_pdf.vector_store import get_collection


def semantic_search(
    query: str,
    top_k: int = TOP_K_DEFAULT,
    score_threshold: float = SCORE_THRESHOLD_DEFAULT,
    collection_name: str | None = None,
    embed_model: str | None = None,
) -> List[dict]:
    if not query.strip():
        return []

    collection = get_collection(name=collection_name, reset=False)
    embedder = GeminiEmbedder(model=embed_model)
    query_embedding = embedder.embed_query(query)

    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    if not result.get("ids") or not result["ids"][0]:
        return []

    items: List[dict] = []
    for doc, meta, distance, item_id in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        result["ids"][0],
    ):
        score = 1.0 - distance if distance is not None else None
        if score is not None and score_threshold is not None and score < score_threshold:
            continue

        items.append(
            {
                "id": item_id,
                "text": doc,
                "score": round(score, 4) if score is not None else None,
                "source": meta.get("source"),
                "page": meta.get("page"),
                "chunk": meta.get("chunk"),
            }
        )

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed PDF chunks")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=TOP_K_DEFAULT)
    parser.add_argument("--score-threshold", type=float, default=SCORE_THRESHOLD_DEFAULT)
    parser.add_argument("--collection", default=None)
    parser.add_argument("--embed-model", default=None)
    args = parser.parse_args()

    results = semantic_search(
        args.query,
        top_k=args.top_k,
        score_threshold=args.score_threshold,
        collection_name=args.collection,
        embed_model=args.embed_model,
    )
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
