from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from tqdm import tqdm

from rag_pdf.chunking import chunk_text
from rag_pdf.gemini_embedder import GeminiEmbedder
from rag_pdf.pdf_loader import extract_text_by_page
from rag_pdf.settings import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBED_BATCH_SIZE,
    EMBED_MODEL,
    EMBED_RPM,
    PDF_DIR,
    STATE_FILE,
)
from rag_pdf.vector_store import get_collection


def _pdf_files(pdf_dir: Path) -> List[Path]:
    return sorted(pdf_dir.glob("*.pdf"))


def _load_state(state_file: Path) -> dict:
    if not state_file.exists():
        return {"files": {}}
    try:
        data = json.loads(state_file.read_text())
    except Exception:
        return {"files": {}}
    if not isinstance(data, dict):
        return {"files": {}}
    data.setdefault("files", {})
    return data


def _save_state(state_file: Path, state: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=2))


def _file_signature(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime": stat.st_mtime}


def _same_signature(left: dict, right: dict) -> bool:
    return left.get("size") == right.get("size") and left.get("mtime") == right.get(
        "mtime"
    )


def _flush_batch(
    collection,
    embedder: GeminiEmbedder,
    batch_ids: List[str],
    batch_docs: List[str],
    batch_metas: List[dict],
) -> int:
    if not batch_docs:
        return 0
    embeddings = embedder.embed_documents(batch_docs)
    upsert = getattr(collection, "upsert", None)
    if callable(upsert):
        upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
            embeddings=embeddings,
        )
    else:
        collection.add(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
            embeddings=embeddings,
        )
    count = len(batch_docs)
    batch_ids.clear()
    batch_docs.clear()
    batch_metas.clear()
    return count


def _existing_sources(collection) -> set[str]:
    try:
        results = collection.get(include=["metadatas"])  # type: ignore[arg-type]
    except Exception:
        return set()

    if isinstance(results, dict):
        metadatas = results.get("metadatas", [])
    else:
        metadatas = results["metadatas"]

    sources = set()
    for meta in metadatas:
        if isinstance(meta, dict):
            source = meta.get("source")
            if source:
                sources.add(source)
    return sources


def ingest_pdfs(
    pdf_dir: Path,
    reset: bool = False,
    resume: bool = False,
    state_file: Path = STATE_FILE,
    collection_name: str = COLLECTION_NAME,
    embed_model: str | None = None,
    embed_rpm: int | None = None,
    only_files: list[str] | None = None,
) -> int:
    if not pdf_dir.exists():
        raise SystemExit(f"PDF directory not found: {pdf_dir}")

    pdf_files = _pdf_files(pdf_dir)
    if not pdf_files:
        raise SystemExit(f"No PDF files found in: {pdf_dir}")

    if only_files:
        name_to_path = {path.name: path for path in pdf_files}
        ordered: List[Path] = []
        missing: List[str] = []
        seen = set()
        for name in only_files:
            if not name or name in seen:
                continue
            seen.add(name)
            path = name_to_path.get(name)
            if path:
                ordered.append(path)
            else:
                missing.append(name)
        if missing:
            missing_list = "\n".join(f"- {name}" for name in missing)
            raise SystemExit(f"Missing PDF files:\n{missing_list}")
        pdf_files = ordered

    if reset and state_file.exists():
        state_file.unlink()

    collection = get_collection(name=collection_name, reset=reset)
    embedder = GeminiEmbedder(model=embed_model, rpm=embed_rpm)

    state = _load_state(state_file) if resume else {"files": {}}
    processed_files = state.get("files", {})
    if resume and not state_file.exists():
        for source in _existing_sources(collection):
            pdf_path = pdf_dir / source
            if pdf_path.exists():
                processed_files[source] = _file_signature(pdf_path)
        if processed_files:
            _save_state(state_file, state)

    batch_ids: List[str] = []
    batch_docs: List[str] = []
    batch_metas: List[dict] = []
    total_chunks = 0

    for pdf_path in tqdm(pdf_files, desc="PDF", unit="file"):
        signature = _file_signature(pdf_path)
        if resume:
            previous = processed_files.get(pdf_path.name)
            if previous and _same_signature(previous, signature):
                continue

        for page_num, text in extract_text_by_page(pdf_path):
            for chunk_index, chunk in enumerate(
                chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
            ):
                chunk_id = f"{pdf_path.stem}-{page_num}-{chunk_index}"
                batch_ids.append(chunk_id)
                batch_docs.append(chunk)
                batch_metas.append(
                    {"source": pdf_path.name, "page": page_num, "chunk": chunk_index}
                )

                if len(batch_docs) >= EMBED_BATCH_SIZE:
                    total_chunks += _flush_batch(
                        collection,
                        embedder,
                        batch_ids,
                        batch_docs,
                        batch_metas,
                    )

        total_chunks += _flush_batch(
            collection,
            embedder,
            batch_ids,
            batch_docs,
            batch_metas,
        )

        if resume:
            processed_files[pdf_path.name] = signature
            _save_state(state_file, state)

    if batch_docs:
        total_chunks += _flush_batch(
            collection,
            embedder,
            batch_ids,
            batch_docs,
            batch_metas,
        )

    return total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDF files into ChromaDB")
    parser.add_argument("--pdf-dir", default=str(PDF_DIR))
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--embed-model", default=EMBED_MODEL)
    parser.add_argument("--embed-rpm", type=int, default=EMBED_RPM)
    parser.add_argument("--state-file", default=str(STATE_FILE))
    parser.add_argument("--only-file", action="append", default=[])
    args = parser.parse_args()

    total = ingest_pdfs(
        Path(args.pdf_dir),
        reset=args.reset,
        resume=args.resume,
        state_file=Path(args.state_file),
        collection_name=args.collection,
        embed_model=args.embed_model,
        embed_rpm=args.embed_rpm,
        only_files=args.only_file,
    )
    print(f"Indexed {total} chunks")


if __name__ == "__main__":
    main()
