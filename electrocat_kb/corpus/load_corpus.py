"""Load the bibliographic/abstract layer into a separate retrievable table.

This layer is deliberately separated from the full-text chunks. Its output can
help with topic discovery and finding papers to fetch, but it cannot support
claims about values or methods that appear only in a paper's body or SI.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from ..ingest.hash_embed import embed_text
from ..store.sqlite_store import Store


def _id(doi: str, record_id: str) -> str:
    return "oa:" + (doi or record_id)


def load(store: Store, path: str | Path) -> dict[str, Any]:
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    store.con.executescript(
        """
        CREATE TABLE IF NOT EXISTS catalog (
          id TEXT PRIMARY KEY,
          record_id TEXT, doi TEXT, title TEXT, abstract TEXT, year INTEGER,
          publication_date TEXT, authors TEXT, journal TEXT, type TEXT,
          language TEXT, cited_by_count INTEGER, is_oa INTEGER,
          oa_pdf_url TEXT, oa_landing_url TEXT, source TEXT, source_url TEXT,
          relevance REAL, matched_queries TEXT, content_sha256 TEXT,
          recent_citations_since_2023 INTEGER DEFAULT 0,
          contribution_role TEXT DEFAULT 'unclassified',
          discovery_route TEXT DEFAULT 'topic_query',
          review_status TEXT DEFAULT 'candidate',
          current_use_status TEXT DEFAULT 'unreviewed',
          scope_status TEXT DEFAULT 'unclassified',
          created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_catalog_doi ON catalog(doi);
        CREATE INDEX IF NOT EXISTS idx_catalog_year ON catalog(year);
        CREATE TABLE IF NOT EXISTS catalog_queries (
          id INTEGER PRIMARY KEY AUTOINCREMENT, catalog_id TEXT, query TEXT,
          query_rank INTEGER, UNIQUE(catalog_id, query)
        );
        """
    )
    existing_cols = {row[1] for row in store.con.execute("PRAGMA table_info(catalog)")}
    for name, typ, default in (
        ("recent_citations_since_2023", "INTEGER", "0"),
        ("contribution_role", "TEXT", "'unclassified'"),
        ("discovery_route", "TEXT", "'topic_query'"),
        ("review_status", "TEXT", "'candidate'"),
        ("current_use_status", "TEXT", "'unreviewed'"),
        ("scope_status", "TEXT", "'unclassified'"),
    ):
        if name not in existing_cols:
            store.con.execute(f"ALTER TABLE catalog ADD COLUMN {name} {typ} DEFAULT {default}")
    store.con.commit()
    before_ids = {row[0] for row in store.con.execute("SELECT id FROM catalog")}
    loaded = 0
    for r in rows:
        cid = _id(r.get("doi", ""), r.get("record_id", ""))
        content = json.dumps(r, ensure_ascii=False, sort_keys=True).encode("utf-8")
        sha = hashlib.sha256(content).hexdigest()
        old = store.con.execute("SELECT content_sha256 FROM catalog WHERE id=?", (cid,)).fetchone()
        recent = int(r.get("recent_citations_since_2023") or 0)
        role = r.get("contribution_role") or "unclassified"
        year = int(r.get("year") or 0)
        # Screening hint only: no automatic verdict on scientific quality.
        if year and year < 2015 and recent < 25:
            # Retained for audit and history-of-method questions, but excluded
            # from default current-use retrieval unless explicitly requested.
            current_use = "archived_history_only"
        elif year and year < 2015:
            current_use = "enduring_use_candidate"
        elif recent > 0:
            current_use = "active_use_candidate"
        else:
            current_use = "emerging_unassessed_candidate"
        relevance = float(r.get("relevance") or 0)
        text = f"{r.get('title') or ''} {r.get('abstract') or ''}".lower()
        # Keyword search alone can smuggle photocatalysis / thermal chemistry
        # into a CO2 corpus because they share molecules and methods.
        off_domain = bool(re.search(r"\b(photocatal|photoelectro|thermal catal|hydrothermal|thermocatal|electrolysis|fuel cell)\b", text))
        if off_domain and not re.search(r"\b(well[- ]defined|single[- ]crystal|surface facet|explicit water|interfacial water|constant[- ]potential)\b", text):
            scope = "out_of_scope_for_current_core"
        elif relevance >= 4.0:
            scope = "direct_scope_candidate"
        elif relevance >= 3.0:
            scope = "adjacent_scope_candidate"
        else:
            scope = "out_of_scope_for_current_core"
        if not old or old["content_sha256"] != sha:
            store.con.execute(
                """INSERT INTO catalog
                (id,record_id,doi,title,abstract,year,publication_date,authors,journal,type,language,
                 cited_by_count,is_oa,oa_pdf_url,oa_landing_url,source,source_url,relevance,matched_queries,content_sha256,
                 recent_citations_since_2023,contribution_role,discovery_route,review_status,current_use_status,scope_status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                record_id=excluded.record_id, doi=excluded.doi, title=excluded.title,
                abstract=excluded.abstract, year=excluded.year, publication_date=excluded.publication_date,
                authors=excluded.authors, journal=excluded.journal, type=excluded.type, language=excluded.language,
                cited_by_count=excluded.cited_by_count, is_oa=excluded.is_oa,
                oa_pdf_url=excluded.oa_pdf_url, oa_landing_url=excluded.oa_landing_url,
                source=excluded.source, source_url=excluded.source_url, relevance=excluded.relevance,
                matched_queries=excluded.matched_queries, content_sha256=excluded.content_sha256,
                recent_citations_since_2023=excluded.recent_citations_since_2023,
                contribution_role=excluded.contribution_role, discovery_route=excluded.discovery_route,
                review_status=excluded.review_status, current_use_status=excluded.current_use_status,
                scope_status=excluded.scope_status""",
                (
                    cid, r.get("record_id"), r.get("doi"), r.get("title"), r.get("abstract"),
                    r.get("year"), r.get("publication_date"), r.get("authors"), r.get("journal"),
                    r.get("type"), r.get("language"), r.get("cited_by_count") or 0,
                    int((r.get("open_access") or {}).get("is_oa", False)),
                    r.get("oa_pdf_url"), r.get("oa_landing_url"), "openalex",
                    r.get("source_url"), r.get("relevance"), json.dumps(r.get("matched_queries") or [], ensure_ascii=False), sha,
                    recent, role, r.get("discovery_route") or "topic_query", "candidate", current_use, scope,
                ),
            )
            store.con.execute("DELETE FROM catalog_queries WHERE catalog_id=?", (cid,))
            for q in r.get("matched_queries") or []:
                store.con.execute("INSERT OR IGNORE INTO catalog_queries(catalog_id,query) VALUES (?,?)", (cid, q))
            loaded += 1
        else:
            # A content hash does not include derived triage labels. Refresh
            # them on every load so an upgrade cannot leave old statuses.
            store.con.execute(
                "UPDATE catalog SET recent_citations_since_2023=?, contribution_role=?, discovery_route=?, "
                "current_use_status=?, scope_status=? WHERE id=?",
                (recent, role, r.get("discovery_route") or "topic_query", current_use, scope, cid),
            )
    store.con.commit()
    after_ids = {row[0] for row in store.con.execute("SELECT id FROM catalog")}
    preserved = len(before_ids - after_ids)
    total = store.con.execute("SELECT COUNT(*) FROM catalog").fetchone()[0]
    return {
        "source_rows": len(rows), "upserted": loaded, "preserved_previous_records_not_in_latest_snapshot": preserved, "catalog_total": total,
        "with_abstract": store.con.execute("SELECT COUNT(*) FROM catalog WHERE abstract <> ''").fetchone()[0],
        "with_oa_pdf_url": store.con.execute("SELECT COUNT(*) FROM catalog WHERE oa_pdf_url <> ''").fetchone()[0],
    }


def search_catalog(
    store: Store,
    query: str,
    *,
    year_from: int | None = None,
    year_to: int | None = None,
    only_oa: bool = False,
    only_abstract: bool = False,
    include_history: bool = False,
    include_adjacent: bool = False,
    limit: int = 10,
) -> dict[str, Any]:
    """Rank abstract/title records. Clearly marks evidence_level=catalog."""
    import math
    import re

    def toks(s: str) -> list[str]:
        s = (s or "").lower()
        en = re.findall(r"[a-z0-9]+", s)
        zh = re.findall(r"[\u4e00-\u9fff]", s)
        return en + zh

    qt = set(toks(query))
    if not qt:
        return {"confidence": "none", "evidences": [], "note": "无检索词"}
    rows = [dict(r) for r in store.con.execute("SELECT * FROM catalog").fetchall()]
    filtered = []
    for r in rows:
        if year_from is not None and (r.get("year") is None or r["year"] < year_from):
            continue
        if year_to is not None and (r.get("year") is None or r["year"] > year_to):
            continue
        if only_oa and not r.get("oa_pdf_url"):
            continue
        if only_abstract and not r.get("abstract"):
            continue
        # Default results are for present use. Historical work remains in the
        # table and can be retrieved explicitly for a history-of-method query.
        if not include_history and r.get("current_use_status") == "archived_history_only":
            continue
        if not include_adjacent and r.get("scope_status") == "out_of_scope_for_current_core":
            continue
        filtered.append(r)
    if not filtered:
        return {"confidence": "none", "evidences": [], "note": "文献目录筛选后没有匹配记录；不等于没有相关论文"}
    docs = []
    for r in filtered:
        title = toks(r.get("title", ""))
        abstract = toks(r.get("abstract", ""))
        docs.append((Counter(title), Counter(abstract), len(title), len(abstract)))
    n = len(docs)
    df_t = Counter()
    df_a = Counter()
    for t, a, _, _ in docs:
        df_t.update(set(t))
        df_a.update(set(a))
    avg_t = sum(d[2] for d in docs) / n
    avg_a = sum(d[3] for d in docs) / n

    def bm25(tokens: Counter, length: int, avg: float, df: Counter) -> float:
        v = 0.0
        for term in qt:
            if not tokens[term]:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            v += idf * (tokens[term] * 2.5) / (tokens[term] + 1.5 * (0.25 + 0.75 * length / max(avg, 1)))
        return v

    scored = []
    for r, (t, a, tl, al) in zip(filtered, docs):
        ts = bm25(t, tl, avg_t, df_t)
        as_ = bm25(a, al, avg_a, df_a)
        lexical = ts + 0.5 * as_
        if lexical > 0:
            score = lexical + 0.05 * float(r.get("relevance") or 0)
            scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    out = []
    for score, r in scored[: max(1, min(limit, 50))]:
        out.append(
            {
                "evidence_level": "catalog",
                "record_id": r["id"],
                "title": r["title"],
                "doi": r["doi"],
                "year": r["year"],
                "journal": r["journal"],
                "authors": r["authors"],
                "abstract": r["abstract"],
                "has_abstract": bool(r["abstract"]),
                "oa_pdf_url": r["oa_pdf_url"],
                "landing_url": r["oa_landing_url"],
                "cited_by_count": r["cited_by_count"],
                "score": round(score, 4),
                "recent_citations_since_2023": r.get("recent_citations_since_2023") or 0,
                "contribution_role": r.get("contribution_role") or "unclassified",
                "discovery_route": r.get("discovery_route") or "topic_query",
                "review_status": r.get("review_status") or "candidate",
                "current_use_status": r.get("current_use_status") or "unreviewed",
                "scope_status": r.get("scope_status") or "unclassified",
                "selection_note": "Topical candidate; bibliometric labels are screening hints, not proof of quality.",
                "usable_for": "topic discovery / screening only; not proof of methods, parameters or mechanisms",
            }
        )
    top = scored[0][0] if scored else 0
    conf = "high" if top >= 6 else ("low" if top >= 2 else "none")
    return {
        "confidence": conf,
        "evidences": out,
        "matched": len(scored),
        "filters": {"year_from": year_from, "year_to": year_to, "only_oa": only_oa, "only_abstract": only_abstract,
                    "include_history": include_history, "include_adjacent": include_adjacent},
        "warnings": [
            "目录层只证明论文存在并含该摘要/题名；不能据此回答正文方法或参数。",
            "检索是命名查询的聚焦文献集，不是系统综述；未命中不代表不存在相关研究。",
        ],
    }


def main() -> None:
    import argparse
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(here / "data" / "kb.sqlite"))
    ap.add_argument("--records", default=str(here / "data" / "corpus" / "openalex_records.jsonl"))
    args = ap.parse_args()
    print(json.dumps(load(Store(args.db), args.records), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
