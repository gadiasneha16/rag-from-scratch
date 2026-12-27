from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str
    char_start: int
    char_end: int


def chunk_text(text: str, source: str, chunk_size: int = 350, overlap: int = 80) -> List[Chunk]:
    chunks: List[Chunk] = []
    start = 0
    idx = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        snippet = text[start:end].strip()
        if snippet:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::c{idx}",
                    source=source,
                    text=snippet,
                    char_start=start,
                    char_end=end,
                )
            )
            idx += 1
        if end == n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def load_directory(folder: str) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8")
            all_chunks.extend(chunk_text(text, path.name))
    return all_chunks
