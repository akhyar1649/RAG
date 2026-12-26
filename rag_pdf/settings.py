from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


DATA_DIR = _resolve_path(os.getenv("RAG_DATA_DIR", "data"))
PDF_DIR = _resolve_path(os.getenv("RAG_PDF_DIR", DATA_DIR / "pdfs"))
CHROMA_DIR = _resolve_path(os.getenv("RAG_CHROMA_DIR", DATA_DIR / "chroma"))
STATE_FILE = _resolve_path(os.getenv("RAG_STATE_FILE", DATA_DIR / "ingest_state.json"))

COLLECTION_NAME = os.getenv("RAG_COLLECTION", "pdf_chunks")
COLLECTION_E2 = os.getenv("RAG_COLLECTION_E2", COLLECTION_NAME)
COLLECTION_E1 = os.getenv("RAG_COLLECTION_E1", "pdf_chunks_e1")

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))

API_VERSION = os.getenv("GEMINI_API_VERSION", "v1")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
EMBED_MODEL_E2 = os.getenv("RAG_EMBED_MODEL_E2", EMBED_MODEL)
EMBED_MODEL_E1 = os.getenv("RAG_EMBED_MODEL_E1", "gemini-embedding-001")
EMBED_RPM = int(os.getenv("RAG_EMBED_RPM", "0"))

TOP_K_DEFAULT = int(os.getenv("RAG_TOP_K", "5"))
SCORE_THRESHOLD_DEFAULT = float(os.getenv("RAG_SCORE_THRESHOLD", "0.2"))
EMBED_BATCH_SIZE = int(os.getenv("RAG_EMBED_BATCH_SIZE", "16"))
