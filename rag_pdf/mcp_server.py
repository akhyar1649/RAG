from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from rag_pdf.search import semantic_search
from rag_pdf.settings import (
    COLLECTION_E1,
    COLLECTION_E2,
    EMBED_MODEL_E1,
    EMBED_MODEL_E2,
    SCORE_THRESHOLD_DEFAULT,
    TOP_K_DEFAULT,
)

mcp = FastMCP("pdf-rag")


@mcp.tool()
def search_pdfs(
    query: str,
    top_k: int = TOP_K_DEFAULT,
    score_threshold: float = SCORE_THRESHOLD_DEFAULT,
):
    """Semantic search over indexed PDFs."""
    return semantic_search(
        query,
        top_k=top_k,
        score_threshold=score_threshold,
        collection_name=COLLECTION_E2,
        embed_model=EMBED_MODEL_E2,
    )


@mcp.tool()
def search_pdfs_e1(
    query: str,
    top_k: int = TOP_K_DEFAULT,
    score_threshold: float = SCORE_THRESHOLD_DEFAULT,
):
    """Semantic search over embedding-1 collection."""
    return semantic_search(
        query,
        top_k=top_k,
        score_threshold=score_threshold,
        collection_name=COLLECTION_E1,
        embed_model=EMBED_MODEL_E1,
    )


@mcp.tool()
def search_pdfs_e2(
    query: str,
    top_k: int = TOP_K_DEFAULT,
    score_threshold: float = SCORE_THRESHOLD_DEFAULT,
):
    """Semantic search over embedding-2 collection."""
    return semantic_search(
        query,
        top_k=top_k,
        score_threshold=score_threshold,
        collection_name=COLLECTION_E2,
        embed_model=EMBED_MODEL_E2,
    )


if __name__ == "__main__":
    mcp.run()
