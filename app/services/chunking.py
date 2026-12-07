"""Page-aware chunking: a chunk never crosses a page boundary, so every chunk
maps to exactly one page => exact page citations."""
import re
from dataclasses import dataclass

from .parsing import ParsedPage


@dataclass
class Chunk:
    page: int
    index: int
    type: str   # 'text' | 'table'
    text: str


def _split_sentences(par: str, size: int) -> list[str]:
    parts, buf = [], ""
    for s in re.split(r"(?<=[.!?])\s+", par):
        while len(s) > size:                       # pathological: one giant "sentence"
            cut = s.rfind(" ", 0, size)
            if cut <= 0:
                cut = size
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(s[:cut].strip())
            s = s[cut:].strip()
        if buf and len(buf) + 1 + len(s) > size:
            parts.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf)
    return [p for p in parts if p]


def _tail(text: str, n: int) -> str:
    if n <= 0 or len(text) <= n:
        return "" if n <= 0 else text
    t = text[-n:]
    i = t.find(" ")
    return t[i + 1:] if i != -1 else t


def split_text(text: str, size: int, overlap: int) -> list[str]:
    units: list[str] = []
    for p in re.split(r"\n{2,}", text):
        p = p.strip()
        if not p:
            continue
        units.extend([p] if len(p) <= size else _split_sentences(p, size))
    chunks, buf = [], ""
    for u in units:
        if buf and len(buf) + 2 + len(u) > size:
            chunks.append(buf)
            tail = _tail(buf, overlap)
            buf = f"{tail}\n\n{u}" if tail else u
        else:
            buf = f"{buf}\n\n{u}" if buf else u
    if buf.strip():
        chunks.append(buf)
    return chunks


def split_table(md: str, max_chars: int) -> list[str]:
    """Split a long markdown table by rows, repeating the header in every piece."""
    lines = md.split("\n")
    if len(md) <= max_chars or len(lines) <= 3:
        return [md]
    header, rows = lines[:2], lines[2:]
    pieces, cur = [], []
    for r in rows:
        if cur and len("\n".join(header + cur + [r])) > max_chars:
            pieces.append("\n".join(header + cur))
            cur = []
        cur.append(r)
    if cur:
        pieces.append("\n".join(header + cur))
    return pieces


def chunk_pages(pages: list[ParsedPage], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    out: list[Chunk] = []
    for p in pages:
        for piece in split_text("\n\n".join(p.blocks), size, overlap):
            out.append(Chunk(p.number, len(out), "text", piece))
        for tbl in p.tables:
            for piece in split_table(tbl, size * 2):
                out.append(Chunk(p.number, len(out), "table", piece))
    return out
