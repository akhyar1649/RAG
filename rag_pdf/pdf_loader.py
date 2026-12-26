from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

from pypdf import PdfReader


def extract_text_by_page(pdf_path: Path) -> Iterator[Tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        yield index, text
