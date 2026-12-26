from __future__ import annotations

import argparse
from pathlib import Path
from collections import defaultdict

from rag_pdf.settings import COLLECTION_NAME, CHROMA_DIR
from rag_pdf.vector_store import get_collection


def export_to_txt(collection_name: str = COLLECTION_NAME, output_dir: str = "data/exported"):
    """Export semua chunks dari ChromaDB ke file TXT."""
    
    # Setup output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get collection
    collection = get_collection(name=collection_name, reset=False)
    
    # Get all data
    try:
        results = collection.get(include=["documents", "metadatas"])
    except Exception as e:
        print(f"Error getting data from collection: {e}")
        return
    
    if not results or not results.get("documents"):
        print("Tidak ada data di collection ini")
        return
    
    # Group by source file
    by_source = defaultdict(list)
    for doc, meta in zip(results["documents"], results["metadatas"]):
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        chunk = meta.get("chunk", "?")
        by_source[source].append({
            "text": doc,
            "page": page,
            "chunk": chunk
        })
    
    # Export each source to separate file
    for source, chunks in by_source.items():
        # Sanitize filename
        safe_source = source.replace(".pdf", "").replace("/", "_").replace("\\", "_")
        output_file = output_path / f"{safe_source}_chunks.txt"
        
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(f"Source: {source}\n")
            f.write(f"Total chunks: {len(chunks)}\n")
            f.write("=" * 80 + "\n\n")
            
            for chunk_data in chunks:
                f.write(f"[Page {chunk_data['page']}, Chunk {chunk_data['chunk']}]\n")
                f.write(f"{chunk_data['text']}\n")
                f.write("-" * 80 + "\n\n")
        
        print(f"✅ Exported: {output_file} ({len(chunks)} chunks)")
    
    print(f"\n📁 Total files exported: {len(by_source)}")
    print(f"📂 Output directory: {output_path.absolute()}")


def export_to_single_txt(collection_name: str = COLLECTION_NAME, output_file: str = "data/all_chunks.txt"):
    """Export semua chunks ke satu file TXT besar."""
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Get collection
    collection = get_collection(name=collection_name, reset=False)
    
    # Get all data
    try:
        results = collection.get(include=["documents", "metadatas"])
    except Exception as e:
        print(f"Error getting data from collection: {e}")
        return
    
    if not results or not results.get("documents"):
        print("Tidak ada data di collection ini")
        return
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("SEMUA CHUNKS DARI CHROMADB\n")
        f.write("=" * 80 + "\n\n")
        
        for doc, meta in zip(results["documents"], results["metadatas"]):
            source = meta.get("source", "unknown")
            page = meta.get("page", "?")
            chunk = meta.get("chunk", "?")
            
            f.write(f"[Source: {source} | Page: {page} | Chunk: {chunk}]\n")
            f.write(f"{doc}\n")
            f.write("-" * 80 + "\n\n")
    
    print(f"✅ Exported: {output_path.absolute()} ({len(results['documents'])} chunks)")


def main():
    parser = argparse.ArgumentParser(description="Export chunks dari ChromaDB ke file TXT")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Nama collection")
    parser.add_argument("--output-dir", default="data/exported", help="Directory output")
    parser.add_argument("--single", action="store_true", help="Export ke satu file saja")
    parser.add_argument("--output-file", default="data/all_chunks.txt", help="File output untuk mode single")
    args = parser.parse_args()
    
    if args.single:
        export_to_single_txt(args.collection, args.output_file)
    else:
        export_to_txt(args.collection, args.output_dir)


if __name__ == "__main__":
    main()