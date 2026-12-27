from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def parse_docx(path: Path) -> list[dict[str, Any]]:
    """Parse DOCX paragraphs and tables in exact document order."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    elems: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            t = Paragraph(child, doc).text.strip()
            if t:
                elems.append(t)
        elif tag == "tbl":
            tbl = Table(child, doc)
            rows_txt = []
            for row in tbl.rows:
                cells = [re.sub(r"\s+", " ", c.text.strip()) for c in row.cells]
                line = " | ".join(cells)
                if line.replace("|", "").strip():
                    rows_txt.append(line)
            if rows_txt:
                elems.append("\n".join(rows_txt))
    pages: list[dict[str, Any]] = []
    buf: list[str] = []
    blen = 0
    pno = 1
    for el in elems:
        if blen + len(el) + 2 > 3500 and buf:
            pages.append({"page": pno, "text": "\n\n".join(buf), "blocks": [], "text_source": "docx"})
            pno += 1
            buf = [el]
            blen = len(el)
        else:
            buf.append(el)
            blen += len(el) + 2
    if buf:
        pages.append({"page": pno, "text": "\n\n".join(buf), "blocks": [], "text_source": "docx"})
    return pages


def parse_pdf(path: str | Path) -> list[dict[str, Any]]:
    """Extract page text from PDF (PyMuPDF), DOCX, TXT, or MD files."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        ocr_path = path.with_suffix(path.suffix + ".ocr.json")
        if ocr_path.is_file():
            payload = json.loads(ocr_path.read_text(encoding="utf-8"))
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            pages = payload.get("pages") or []
            if (payload.get("source_sha256") == actual_sha
                    and payload.get("ocr_engine")
                    and len(pages) == int(payload.get("total_pages") or 0)
                    and all(p.get("method") == "rapidocr" and isinstance(p.get("text"), str)
                            and isinstance(p.get("page"), int) for p in pages)):
                return [{"page": p["page"], "text": p["text"], "blocks": [],
                         "text_source": "ocr", "ocr_engine": payload.get("ocr_engine"),
                         "ocr_source_sha256": actual_sha} for p in pages]

    if ext == ".docx":
        return parse_docx(path)

    if ext != ".pdf":
        return [{"page": 1, "text": path.read_text(encoding="utf-8", errors="ignore"),
                 "blocks": [], "text_source": "text"}]

    import pymupdf

    doc = pymupdf.open(str(path))
    pages: list[dict[str, Any]] = []
    try:
        for i, page in enumerate(doc, start=1):
            raw = page.get_text("dict")
            blocks = []
            lines = []
            for b in raw.get("blocks", []):
                if b.get("type") != 0:
                    continue
                block_lines = []
                for line in b.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    txt = "".join(s.get("text", "") for s in spans)
                    block_lines.append(txt)
                    lines.append(txt)
                text = " ".join(block_lines).strip()
                if text:
                    blocks.append({"bbox": [round(float(x), 1) for x in b.get("bbox", [])],
                                   "text": text})
            pages.append({"page": i, "text": "\n".join(lines), "blocks": blocks, "text_source": "pdf_text"})
    finally:
        doc.close()
    return pages
