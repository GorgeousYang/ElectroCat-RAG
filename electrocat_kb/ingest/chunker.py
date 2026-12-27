from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .parser import parse_pdf


def _chunk_pages(pages: list[dict], chunk_size: int = 1200, overlap: int = 150) -> list[dict]:
    chunks: list[dict] = []
    for pg in pages:
        raw_text = (pg.get("text") or "").strip()
        text = re.sub(r"\s+", " ", raw_text)
        if not text:
            continue
        src_blocks = pg.get("blocks") or []
        block_texts = [b["text"].strip() for b in src_blocks if b.get("text", "").strip()]
        paras = block_texts or [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
        section = pg.get("section", "")
        if len(paras) > 1:
            buf = ""
            for p in paras:
                p_norm = re.sub(r"\s+", " ", p)
                if len(buf) + len(p_norm) + 1 <= chunk_size:
                    buf = (buf + "\n" + p_norm).strip()
                else:
                    if buf:
                        chunks.append({"page": pg["page"], "text": buf, "section": section,
                                       "bbox": _bbox_for_text(buf, src_blocks)})
                    buf = p_norm
            if buf:
                chunks.append({"page": pg["page"], "text": buf, "section": section,
                               "bbox": _bbox_for_text(buf, src_blocks)})
            continue
        start = 0
        n = len(text)
        while start < n:
            end = min(n, start + chunk_size)
            piece = text[start:end]
            chunks.append({"page": pg["page"], "text": piece, "section": section,
                           "bbox": _bbox_for_text(piece, src_blocks)})
            if end >= n:
                break
            start = end - overlap
    return chunks


def _bbox_for_text(text: str, src_blocks: list[dict]) -> list[float] | None:
    if not src_blocks:
        return None
    norm_text = re.sub(r"\s+", " ", text).strip()
    found = []
    for b in src_blocks:
        val = re.sub(r"\s+", " ", b.get("text", "")).strip()
        if not val:
            continue
        if norm_text.find(val) >= 0:
            found.append(b.get("bbox"))
    found = [x for x in found if isinstance(x, list) and len(x) == 4]
    if not found:
        return None
    return [min(x[0] for x in found), min(x[1] for x in found),
            max(x[2] for x in found), max(x[3] for x in found)]


def chunk_document(path: str | Path, doc_type: str = "paper", is_si: bool = False) -> list[dict]:
    path = Path(path)
    pages = parse_pdf(path)
    return chunk_pages(pages, path=path, doc_type=doc_type, is_si=is_si)


def chunk_pages(pages: list[dict], path: str | Path, doc_type: str = "paper",
                is_si: bool = False, source_path: str = "") -> list[dict]:
    path = Path(path)
    base: list[dict]
    if doc_type == "manual":
        manual_blocks: list[dict] = []
        for pg in pages:
            raw = pg.get("text", "")
            blocks = re.split(r"\n(?=#{1,3}\s|\d+\.\d+\s)", raw)
            for b in blocks:
                b = re.sub(r"\s+", " ", b).strip()
                if len(b) < 20:
                    continue
                manual_blocks.append({"page": pg["page"], "text": b[:3000], "section": "",
                                      "bbox": _bbox_for_text(b, pg.get("blocks") or [])})
        base = manual_blocks or _chunk_pages(pages)
    else:
        base = _chunk_pages(pages)

    # Always attach id, parent_id, is_si, text_source, chunk_index, and source_path
    # (fixes the previous manual early-return KeyError: 'id' bug!).
    page_sources = {int(pg["page"]): pg.get("text_source") for pg in pages}
    parents: dict[tuple[int, str], str] = {}
    for i, c in enumerate(base):
        key = (c["page"], c.get("section", ""))
        pid = parents.setdefault(key, hashlib.sha1(f"{path.name}:{key}".encode("utf-8", "ignore")).hexdigest()[:16])
        c["id"] = hashlib.sha1(f"{path.name}:{c['page']}:{i}:{c['text'][:80]}".encode("utf-8", "ignore")).hexdigest()[:20]
        c["parent_id"] = pid
        c["is_si"] = int(is_si)
        c["chunk_index"] = i
        c["source_path"] = source_path
        c["text_source"] = page_sources.get(int(c["page"])) or ("si_pdf" if is_si and path.suffix.lower() == ".pdf" else "pdf_text")
        if c["text_source"] == "ocr":
            c["ocr_engine"] = next((pg.get("ocr_engine") for pg in pages
                                    if int(pg["page"]) == int(c["page"])), None)
    return base
