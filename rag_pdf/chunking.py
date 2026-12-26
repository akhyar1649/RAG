from __future__ import annotations

from typing import List


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: List[str] = []
    text_len = len(cleaned)
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + int(chunk_size * 0.6):
                end = last_space

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks
