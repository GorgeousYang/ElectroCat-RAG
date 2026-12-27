"""Import open-access full texts from Europe PMC as section-aware XML passages.

These are not PDFs and do not carry PDF page numbers. Passage provenance is the
PMCID, section, and paragraph. Only articles with open-access full text are
eligible. Failed identities are recorded, never attached to another paper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

from ..ingest.hash_embed import embed_text
from ..store.sqlite_store import Store

SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"


def norm(x: str | None) -> str:
    return re.sub(r"\s+", " ", x or "").strip()


def flat(x: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", (x or "").lower())


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def text_of(el: ET.Element) -> str:
    """Serialize all text once, preserving subscripts/superscripts and markup.

    Element.iter().text/tail has a subtle duplication hazard (text belongs to
    its parent while a child's tail belongs to the child). Recursive traversal
    makes ownership explicit. CO<sub>2</sub> is rendered CO2, charges H<sup>+</sup>
    as H+, italics stay readable, and xref text stays in its original sentence.
    """
    out: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.text:
            out.append(node.text)
        for child in node:
            tag = local_name(child.tag)
            if tag == "xref":
                out.append(" ")
                walk(child)
                out.append(" ")
            else:
                walk(child)
            if child.tail:
                out.append(child.tail)

    walk(el)
    text = "".join(out)
    # Preserve a visible distinction after merged sub/superscript: "CO 2" can
    # otherwise be tokenized as C, O, and a separate number, whereas "CO2" is
    # the chemical formula. Subscript text is kept contiguous with its host.
    return norm(text)


def parse_xml(xml: bytes) -> dict[str, Any]:
    root = ET.fromstring(xml)
    metadata: dict[str, str] = {}
    for el in root.iter():
        name = local_name(el.tag)
        if name == "article-id":
            t = el.attrib.get("pub-id-type", "").lower()
            value = norm(el.text)
            if t == "doi":
                metadata["doi"] = value.lower()
            elif t == "pmc":
                metadata["pmc"] = value
            elif t in {"pmid", "pmcid"}:
                metadata[t] = value
        elif name == "article-title" and "title" not in metadata:
            metadata["title"] = text_of(el)
        elif name == "journal-title" and "journal" not in metadata:
            metadata["journal"] = text_of(el)
        elif name == "year" and "year" not in metadata:
            try:
                metadata["year"] = str(int(norm(el.text)[:4]))
            except Exception:
                pass
        elif name == "surname" and "authors" not in metadata:
            pass
    names = []
    for contrib in root.findall(".//contrib-group/contrib"):
        if contrib.attrib.get("contrib-type", "author") != "author":
            continue
        surname = next((norm(x.text) for x in contrib.iter() if local_name(x.tag) == "surname"), "")
        given = next((norm(x.text) for x in contrib.iter() if local_name(x.tag) == "given-names"), "")
        if surname:
            names.append(f"{given} {surname}".strip())
    metadata["authors"] = "; ".join(names[:40])

    # Authors first and then the whole body. Exclude references for evidence
    # retrieval; they are citations, not this article's own findings.
    blocks: list[dict[str, Any]] = []
    abstract = root.find(".//abstract")
    if abstract is not None:
        for par in abstract.iter():
            if local_name(par.tag) == "p":
                t = text_of(par)
                if len(t) >= 12:
                    blocks.append({"section": "Abstract", "paragraph": len(blocks) + 1, "text": t})
    body = root.find(".//body")
    if body is not None:
        for sect in body.findall(".//sec"):
            title_el = next((x for x in sect if local_name(x.tag) == "title"), None)
            label_el = next((x for x in sect if local_name(x.tag) == "label"), None)
            title = norm(((label_el.text if label_el is not None else "") or "") + " " + ((title_el.text if title_el is not None else "") or ""))
            # each paragraph belongs to its nearest section; nested sections
            # naturally enumerate after parent, with their own title.
            for par in list(sect):
                if local_name(par.tag) == "p":
                    t = text_of(par)
                    if len(t) >= 40:
                        blocks.append({"section": title or "Body", "paragraph": len(blocks) + 1, "text": t})
    return {"metadata": metadata, "blocks": blocks}


def chunk_passages(blocks: list[dict[str, Any]], target: int = 1400, max_chars: int = 2400) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    buf: list[str] = []
    section = ""
    size = 0
    for i, b in enumerate(blocks):
        if buf and b["section"] != section or (buf and size + len(b["text"]) + 1 > target):
            out.append({"section": section, "paragraph": i - len(buf), "end_paragraph": i,
                        "text": " ".join(buf)[:max_chars], "text_source": "pmc_xml"})
            buf, size = [], 0
        section = b["section"]
        buf.append(b["text"])
        size += len(b["text"]) + 1
    if buf:
        out.append({"section": section, "paragraph": len(blocks) - len(buf), "end_paragraph": len(blocks),
                    "text": " ".join(buf)[:max_chars], "text_source": "pmc_xml"})
    return out


def search_pmc(client: requests.Session, doi: str) -> dict[str, Any] | None:
    r = client.get(
        SEARCH,
        params={"query": f'DOI:"{doi}"', "format": "json", "pageSize": 5, "resultType": "core"},
        timeout=25,
    )
    r.raise_for_status()
    for x in (r.json().get("resultList") or {}).get("result", []):
        pmcid = x.get("pmcid") or ""
        if pmcid and x.get("isOpenAccess") == "Y":
            return {"pmcid": pmcid, "doi": x.get("doi"), "title": x.get("title"),
                    "year": x.get("pubYear"), "authors": x.get("authorString"),
                    "journal": x.get("journalTitle")}
    return None


def import_one(client: requests.Session, store: Store, record: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    doi = (record.get("doi") or "").lower()
    try:
        meta = search_pmc(client, doi)
        if not meta:
            return {"doi": doi, "result": "no_open_fulltext"}
        pmcid = meta["pmcid"]
        r = client.get(FULLTEXT.format(pmcid=pmcid), timeout=40)
        r.raise_for_status()
        from .europepmc_writer import is_xml_document
        if not is_xml_document(r.content):
            return {"doi": doi, "result": "not_xml", "pmcid": pmcid}
        parsed = parse_xml(r.content)
        m = parsed["metadata"]
        # Identity check: DOI in XML must be the target, or title exact match.
        if m.get("doi") != doi:
            if flat(m.get("title")) != flat(record.get("title")):
                return {"doi": doi, "result": "identity_mismatch", "pmcid": pmcid,
                        "xml_doi": m.get("doi"), "xml_title": m.get("title")}
        if not parsed["blocks"]:
            return {"doi": doi, "result": "no_body_passages", "pmcid": pmcid}
        raw_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", doi)[:100]
        (raw_dir / f"{safe}.xml").write_bytes(r.content)
        (raw_dir / f"{safe}.json").write_text(
            json.dumps({"doi": doi, "pmcid": pmcid, "title": record.get("title"),
                        "year": record.get("year"), "authors": record.get("authors"),
                        "journal": record.get("journal"), "source": "Europe PMC OA XML",
                        "url": FULLTEXT.format(pmcid=pmcid)}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        passages = chunk_passages(parsed["blocks"])
        doc_id = "pmc:" + pmcid
        chunks = []
        for i, p in enumerate(passages):
            text = p["text"]
            cid = hashlib.sha1(f"{doi}:{i}:{text[:100]}".encode()).hexdigest()[:20]
            chunks.append({
                "id": cid, "parent_id": "pmc-section:" + hashlib.sha1(f"{pmcid}:{p['section']}".encode()).hexdigest()[:16],
                "text": text, "search_text": text, "summary": text[:160], "questions": [], "keywords": [],
                "page": None, "section": p["section"], "bbox": None, "is_si": 0,
                "embedding": embed_text(text).tolist(), "embedding_backend": "hash",
                "paragraph": p["paragraph"], "end_paragraph": p["end_paragraph"],
                "text_source": "pmc_xml",
            })
        # Add fields for exact paragraph provenance on existing DB schema.
        cols = {r[1] for r in store.con.execute("PRAGMA table_info(chunks)")}
        if "paragraph" not in cols:
            store.con.execute("ALTER TABLE chunks ADD COLUMN paragraph INTEGER")
        if "end_paragraph" not in cols:
            store.con.execute("ALTER TABLE chunks ADD COLUMN end_paragraph INTEGER")
        if "text_source" not in cols:
            store.con.execute("ALTER TABLE chunks ADD COLUMN text_source TEXT")
        store.con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        for c in chunks:
            store.con.execute(
                """INSERT OR REPLACE INTO chunks
                (id,doc_id,parent_id,text,page,section,is_si,bbox,embedding,embedding_backend,summary,questions,keywords,search_text,paragraph,end_paragraph,text_source)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (c["id"], doc_id, c["parent_id"], c["text"], None, c["section"], 0, None,
                 json.dumps(c["embedding"]), "hash", c["summary"], "[]", "[]", c["text"],
                 c["paragraph"], c["end_paragraph"], "pmc_xml"),
            )
        store.upsert_doc(doc_id, title=record.get("title") or m.get("title"), doi=doi,
                         doc_type="paper", path=str(raw_dir / f"{safe}.xml"), parse_quality="pmc_xml",
                         year=record.get("year") or m.get("year"), content_sha256=hashlib.sha256(r.content).hexdigest(),
                         authors=record.get("authors") or m.get("authors") or "",
                         journal=record.get("journal") or m.get("journal") or "")
        store.con.commit()
        return {"doi": doi, "result": "ingested", "pmcid": pmcid, "chunks": len(chunks),
                "sections": sorted(set(c["section"] for c in chunks))}
    except Exception as exc:
        return {"doi": doi, "result": "error", "error": f"{type(exc).__name__}: {str(exc)[:180]}"}


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(here / "data" / "corpus" / "openalex_records.jsonl"))
    ap.add_argument("--db", default=str(here / "data" / "kb.sqlite"))
    ap.add_argument("--raw-dir", default=str(here / "data" / "pmc_xml"))
    ap.add_argument("--log", default=str(here / "data" / "pmc_import.jsonl"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--min-relevance", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--discover", action="store_true", help="discover OA records by Europe PMC query instead of a local list")
    ap.add_argument("--scan-limit", type=int, default=1200, help="records to scan during discovery before skipping indexed DOIs")
    args = ap.parse_args()
    store = Store(args.db)
    client = requests.Session()
    client.trust_env = False
    client.headers.update({"User-Agent": "electrocat-kb/0.2 (open-access PMC import)"})
    indexed_dois = {
        (r[0] or "").lower()
        for r in store.con.execute("SELECT doi FROM docs WHERE parse_quality='pmc_xml' AND doi <> ''")
    }
    if args.discover:
        query = (
            'OPEN_ACCESS:Y AND ("electrochemical CO2 reduction" OR "CO2 electroreduction" OR '
            '"carbon dioxide electroreduction") AND (DFT OR "density functional" OR '
            '"molecular dynamics" OR "ab initio" OR electrolyte OR cation OR anion OR interface OR '
            '"explicit water" OR "solid-liquid")'
        )
        rows = []
        cursor = "*"
        # Scan a wider pool than the import limit, then skip already indexed
        # DOIs. Otherwise reruns only revisit the same newest 300.
        scanned = 0
        while scanned < args.scan_limit and cursor:
            r = client.get(
                SEARCH,
                params={"query": query, "format": "json", "pageSize": 100, "cursorMark": cursor,
                        "resultType": "lite"},
                timeout=35,
            )
            r.raise_for_status()
            data = r.json()
            batch = (data.get("resultList") or {}).get("result") or []
            if not batch:
                break
            for x in batch:
                scanned += 1
                if not x.get("pmcid") or not x.get("doi"):
                    continue
                # Keep a strict apparent relevance gate inside the query set.
                title = norm(x.get("title"))
                if not re.search(r"(?i)co2|carbon dioxide|electroreduction|electrocatal", title):
                    continue
                rows.append({
                    "doi": (x.get("doi") or "").lower(),
                    "pmcid": x.get("pmcid"),
                    "title": title,
                    "year": int(x["pubYear"]) if str(x.get("pubYear", "")).isdigit() else None,
                    "authors": x.get("authorString") or "",
                    "journal": x.get("journalTitle") or "",
                    "relevance": 0,
                })
            next_cursor = data.get("nextCursorMark")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
        # Preserve newest-first order from Europe PMC; this is focused OA
        # discovery, not a complete systematic search.
        rows = [x for x in rows if x["doi"] not in indexed_dois][: args.limit]
        # Existing helper uses the DOI query first. A discovered PMCID is
        # already the exact OA result so call import_one with a lightweight
        # record; it rechecks XML DOI/title below.
    else:
        rows = [json.loads(x) for x in Path(args.records).read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [x for x in rows if x.get("doi") and x["doi"].lower() not in indexed_dois
                and (x.get("relevance") or 0) >= args.min_relevance]
        rows.sort(key=lambda x: (-float(x.get("relevance") or 0), -int(x.get("year") or 0)))
        rows = rows[: args.limit]
    from concurrent.futures import ThreadPoolExecutor, as_completed
    outcomes = []
    # Database writes must stay in one thread; only HTTP gets concurrent.
    def fetch_pmc(record: dict[str, Any]) -> dict[str, Any]:
        meta = {"pmcid": record.get("pmcid")}
        if not meta["pmcid"]:
            meta = search_pmc(client, (record.get("doi") or "").lower())
        if not meta:
            return {"doi": record.get("doi"), "result": "no_open_fulltext"}
        pmcid = meta["pmcid"]
        try:
            r = client.get(FULLTEXT.format(pmcid=pmcid), timeout=35)
            if r.status_code == 404:
                return {"doi": record.get("doi"), "result": "no_fulltext_xml", "pmcid": pmcid}
            r.raise_for_status()
            return {"record": record, "pmcid": pmcid, "xml": r.content}
        except Exception as exc:
            return {"doi": record.get("doi"), "result": "fetch_error", "error": f"{type(exc).__name__}: {str(exc)[:110]}", "pmcid": pmcid}

    # A small pool is polite to EBI and well below their rate limits. Records
    # are collected first, written sequentially with exact provenance.
    from .europepmc_writer import write_xml_record
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch_pmc, r) for r in rows]
        for n, fut in enumerate(as_completed(futures), start=1):
            x = fut.result()
            if "xml" in x:
                x = write_xml_record(store, x["record"], x["pmcid"], x["xml"], Path(args.raw_dir))
            outcomes.append(x)
            if x.get("result") == "ingested" or n % 25 == 0 or x.get("result") in {"identity_mismatch", "error"}:
                print(f"[{n}/{len(rows)}] {x.get('doi')} {x.get('result')} {x.get('chunks','')}", flush=True)
    log = Path(args.log)
    with log.open("a", encoding="utf-8") as f:
        for x in outcomes:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    from collections import Counter
    print(json.dumps({"attempted": len(outcomes), "counts": dict(Counter(x["result"] for x in outcomes)),
                      "fulltext_docs": store.con.execute("SELECT COUNT(*) FROM docs").fetchone()[0],
                      "catalog": store.con.execute("SELECT COUNT(*) FROM catalog").fetchone()[0]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
