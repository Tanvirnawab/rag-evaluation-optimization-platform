import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator

from rageval.contracts import Chunk, ChunkingConfig, Document

_SEPARATORS = ("\n\n", "\n", ". ", " ")  # Best place to cut first.
_WORD_START = re.compile(r"(?<=\s)\S")
# A sentence ends at punctuation, at a blank line, or before a Markdown heading, list item or table row.
# shortcut: "Dr. Smith" is split in two, use a real sentence splitter when that starts to matter.
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+(?![a-z])|\n[ \t]*\n\s*|\n(?=[ \t]*(?:[#|]|[-*+] |\d+\. ))")


def sentence_ends(text: str) -> list[int]:
    """Offsets where a sentence ends, each including the whitespace after it."""
    return [match.end() for match in _SENTENCE_END.finditer(text)]


def chunk_document(document: Document, config: ChunkingConfig) -> list[Chunk]:
    text = document.text
    chunks: list[Chunk] = []
    for start, end in _windows(text, config):
        body = text[start:end].strip()
        start = end - len(text[start:end].lstrip())
        end = start + len(body)
        # A window that adds only whitespace to the previous one would be a duplicate.
        if body and (not chunks or end > chunks[-1].end):
            chunks.append(
                Chunk(document_id=document.id, index=len(chunks), text=body, start=start, end=end)
            )
    return chunks


def _windows(text: str, config: ChunkingConfig) -> Iterator[tuple[int, int]]:
    size, overlap = config.chunk_size, config.chunk_overlap
    ends = sentence_ends(text) if config.strategy == "sentence" else []
    start = 0
    while start + size < len(text):
        limit = start + size
        if config.strategy == "fixed":
            end = limit
            next_start = end - overlap
        elif config.strategy == "recursive":
            end = _cut(text, start, limit)
            word = _WORD_START.search(text, end - overlap, end)
            next_start = word.start() if word else end - overlap
        else:
            last = bisect_right(ends, limit) - 1
            end = ends[last] if last >= 0 and ends[last] > start else _cut(text, start, limit)
            # Overlap is made of whole sentences only, so it can be shorter than configured.
            first = bisect_left(ends, max(end - overlap, start + 1))
            next_start = min(ends[first], end) if first < len(ends) else end
        yield start, end
        start = next_start
    yield start, len(text)


def _cut(text: str, start: int, limit: int) -> int:
    """Cut in the second half of the window: overlap is at most half, so the next one moves on."""
    for separator in _SEPARATORS:
        position = text.rfind(separator, start + (limit - start) // 2, limit)
        if position >= 0:
            return position + len(separator)
    return limit
