"""Messy-PDF parsing with PyMuPDF: per-page text blocks, tables -> markdown,
repeated header/footer removal, optional OCR for scanned pages."""
import io
import re
from collections import Counter
from dataclasses import dataclass, field

import pymupdf


@dataclass
class ParsedPage:
    number: int                                   # 1-based, exactly what the reader sees
    blocks: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)   # markdown tables
    ocr: bool = False
    edges: list[bool] = field(default_factory=list)   # per block: sits in top/bottom page margin?

    @property
    def text(self) -> str:
        return "\n\n".join(self.blocks + self.tables).strip()


def _clean_block(text: str) -> str:
    t = text.replace("\x00", "")
    t = re.sub(r"-\n(?=[a-z])", "", t)            # de-hyphenate "inter-\nnational"
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def _cell(c) -> str:
    return re.sub(r"\s+", " ", str(c or "")).replace("|", "/").strip()


def table_to_markdown(rows: list[list]) -> str:
    clean = [[_cell(c) for c in r] for r in rows or []]
    clean = [r for r in clean if any(r)]
    if len(clean) < 2:
        return ""
    width = max(len(r) for r in clean)
    if width < 2:
        return ""
    clean = [r + [""] * (width - len(r)) for r in clean]
    lines = ["| " + " | ".join(clean[0]) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in clean[1:]]
    return "\n".join(lines)


def _mostly_inside(block: pymupdf.Rect, area: pymupdf.Rect, thr: float = 0.6) -> bool:
    inter = block & area
    ba = block.get_area()
    return ba > 0 and (inter.get_area() / ba) >= thr


def _ocr_page(page: pymupdf.Page) -> str:
    try:
        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=200)
        return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
    except Exception:
        return ""


def _norm_line(t: str) -> str:
    return re.sub(r"\d+", "#", t.lower()).strip()


def strip_repeated_blocks(pages: list[ParsedPage]) -> None:
    """Remove running headers/footers/page numbers: short blocks in the top/bottom page margin
    that repeat on most pages. Body text is never touched."""
    if len(pages) < 3:
        return
    counts: Counter[str] = Counter()
    for p in pages:
        if len(p.edges) != len(p.blocks):
            continue
        counts.update({_norm_line(b) for b, e in zip(p.blocks, p.edges) if e and len(b) < 120})
    cutoff = max(2, int(len(pages) * 0.6))
    repeated = {k for k, v in counts.items() if v >= cutoff and k}
    for p in pages:
        if len(p.edges) != len(p.blocks):
            continue
        keep = [(b, e) for b, e in zip(p.blocks, p.edges) if not (e and len(b) < 120 and _norm_line(b) in repeated)]
        p.blocks, p.edges = [b for b, _ in keep], [e for _, e in keep]


def parse_pdf(data: bytes, enable_ocr: bool = False) -> list[ParsedPage]:
    doc = pymupdf.open(stream=data, filetype="pdf")
    pages: list[ParsedPage] = []
    try:
        for i, page in enumerate(doc, start=1):
            pp = ParsedPage(number=i)
            rects: list[pymupdf.Rect] = []
            try:
                for t in page.find_tables().tables:
                    md = table_to_markdown(t.extract())
                    if md:
                        pp.tables.append(md)
                        rects.append(pymupdf.Rect(t.bbox))
            except Exception:
                pass  # table detection is best-effort
            for b in page.get_text("blocks", sort=True):
                x0, y0, x1, y1, txt, _no, btype = b[:7]
                if btype != 0:
                    continue
                if any(_mostly_inside(pymupdf.Rect(x0, y0, x1, y1), r) for r in rects):
                    continue  # already captured as a table
                c = _clean_block(txt)
                if c:
                    pp.blocks.append(c)
                    pp.edges.append(y1 < page.rect.height * 0.1 or y0 > page.rect.height * 0.9)
            if enable_ocr and len(pp.text) < 30:
                ocr_text = _clean_block(_ocr_page(page))
                if ocr_text:
                    pp.blocks, pp.edges, pp.ocr = [ocr_text], [False], True
            pages.append(pp)
    finally:
        doc.close()
    strip_repeated_blocks(pages)
    return pages
