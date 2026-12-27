from pathlib import Path
from typing import List
from pypdf import PdfReader
from src.ingest.chunker import Chunk, chunk_text


def load_file(path: Path) -> List[Chunk]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")
        return chunk_text(text, path.name)
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        chunks: List[Chunk] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                page_chunks = chunk_text(text, f"{path.name}#p{page_num}")
                chunks.extend(page_chunks)
        return chunks
    return []


def load_documents(folder: str) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for path in sorted(Path(folder).glob("*")):
        if path.is_file():
            all_chunks.extend(load_file(path))
    return all_chunks
