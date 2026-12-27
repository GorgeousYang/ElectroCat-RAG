"""Incrementally maintained full-text index derived from the knowledge base.

The source SQLite database is opened read-only.  This module writes only to a
separate derived database beside it.  The index stores exactly the tokens
produced by ``hybrid._tokens`` for the fields used by the original BM25 index;
SQLite FTS5 supplies the inverted index so queries no longer retokenize every
paragraph on every request.
"""
from __future__ import annotations

import json
import hashlib
import math
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .hybrid import _tokens


def _text_for(c: sqlite3.Row) -> str:
    keywords = c["keywords"] or []
    if isinstance(keywords, str):
        try:
            keywords = json.loads(keywords)
        except (TypeError, ValueError):
            keywords = []
    return " ".join(filter(None, [
        c["search_text"], c["text"], c["summary"] or "",
        " ".join(keywords) if isinstance(keywords, list) else "",
    ]))


_SCHEMA_VERSION = "3"


def _source_signature(path: Path) -> str:
    """Include SQLite's WAL/SHM because commits may not touch the main file."""
    parts = []
    for candidate in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
        try:
            st = candidate.stat()
            parts.append((candidate.name, st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            parts.append((candidate.name, 0, 0))
    return json.dumps(parts)


def _source_hash(c: sqlite3.Row) -> str:
    raw = "\0".join(str(c[k] or "") for k in ("text", "summary", "keywords", "search_text"))
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


class LexicalIndex:
    def __init__(self, source_path: str | Path) -> None:
        self.source = Path(source_path).resolve()
        self.path = self.source.with_name(self.source.name + ".lexical.sqlite")

    def sync(self) -> bool:
        """Bring the derived index up to date. Returns True when it is usable."""
        src = dst = dummy = None
        try:
            src = sqlite3.connect(self.source.as_uri() + "?mode=ro", uri=True)
            src.row_factory = sqlite3.Row
            dst = sqlite3.connect(str(self.path), timeout=30)
            dst.execute("PRAGMA journal_mode=WAL")
            dst.execute("PRAGMA synchronous=NORMAL")
            dst.execute("CREATE TABLE IF NOT EXISTS lexical_meta(k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            version = dst.execute(
                "SELECT v FROM lexical_meta WHERE k='schema_version'"
            ).fetchone()
            if version is None or version[0] != _SCHEMA_VERSION:
                # This file is disposable and derived from kb.sqlite. A schema
                # upgrade must remove old primary keys before repopulating it.
                dst.execute("DROP TABLE IF EXISTS chunk_fts")
                dst.execute("DROP TABLE IF EXISTS indexed_chunks")
                dst.execute("DROP TABLE IF EXISTS chunk_lengths")
                dst.execute("DROP TABLE IF EXISTS term_postings")
            dst.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts "
                "USING fts5(tokens, doc_id UNINDEXED, chunk_id UNINDEXED)"
            )
            dst.execute(
                "CREATE TABLE IF NOT EXISTS indexed_chunks("
                "chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, rowid INTEGER NOT NULL, "
                "source_hash TEXT NOT NULL)"
            )
            dst.execute(
                "CREATE TABLE IF NOT EXISTS chunk_lengths("
                "chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, length INTEGER NOT NULL)"
            )
            dst.execute(
                "CREATE TABLE IF NOT EXISTS term_postings("
                "term TEXT NOT NULL, chunk_id TEXT NOT NULL, doc_id TEXT NOT NULL, "
                "tf INTEGER NOT NULL, PRIMARY KEY(term,chunk_id)) WITHOUT ROWID"
            )
            dst.execute("CREATE INDEX IF NOT EXISTS idx_postings_term_tf ON term_postings(term,tf DESC)")
            dst.execute(
                "INSERT OR REPLACE INTO lexical_meta(k,v) VALUES ('schema_version',?)",
                (_SCHEMA_VERSION,),
            )
            dst.commit()
            signature = _source_signature(self.source)
            last_signature = dst.execute(
                "SELECT v FROM lexical_meta WHERE k='source_signature'"
            ).fetchone()
            if last_signature and last_signature[0] == signature:
                return bool(dst.execute("SELECT 1 FROM indexed_chunks LIMIT 1").fetchone())

            docs = src.execute(
                "SELECT d.id,d.doi,d.parse_quality,d.doc_type,"
                "(SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id) n_chunks "
                "FROM docs d"
            ).fetchall()
            docs = [dict(r) for r in docs]
            # Match Store.all_chunks: one canonical document per DOI, preferring
            # structured PMC XML over PDF text. Non-DOI documents pass through.
            selected: dict[str, dict[str, Any]] = {}
            for d in docs:
                if not d.get("doi"):
                    selected[d["id"]] = d
                    continue
                key = str(d["doi"]).lower()
                old = selected.get(key)
                if old is None or (d.get("parse_quality") == "pmc_xml" and old.get("parse_quality") != "pmc_xml"):
                    selected[key] = d
            wanted = {d["id"]: int(d["n_chunks"]) for d in selected.values()}
            # Content hashes catch in-place corrections (for example privacy
            # cleanup) that do not change a document's chunk count.
            wanted_hashes: dict[str, dict[str, str]] = {}
            for doc_id, n_chunks in wanted.items():
                if n_chunks <= 0:
                    continue
                rows = src.execute(
                    "SELECT id,doc_id,text,summary,keywords,search_text FROM chunks WHERE doc_id=?",
                    (doc_id,),
                ).fetchall()
                wanted_hashes[doc_id] = {r["id"]: _source_hash(r) for r in rows}
            # Compare chunk ids/counts without scanning the full FTS table.
            current_counts = {
                r[0]: int(r[1])
                for r in dst.execute("SELECT doc_id,COUNT(*) FROM indexed_chunks GROUP BY doc_id")
            }
            current_hashes: dict[str, dict[str, str]] = {}
            for r in dst.execute("SELECT doc_id,chunk_id,source_hash FROM indexed_chunks"):
                current_hashes.setdefault(r[0], {})[r[1]] = r[2]
            # A pre-postings cache (the first benchmark version) has no
            # lengths. Treat it as stale so the exact-scoring schema replaces
            # it automatically, without touching the source database.
            n_indexed = sum(current_counts.values())
            n_lengths = int(dst.execute("SELECT COUNT(*) FROM chunk_lengths").fetchone()[0])
            if n_lengths != n_indexed:
                current_counts = {}
                current_hashes = {}
            remove_docs = [
                d for d in set(current_counts) | set(current_hashes)
                if wanted.get(d) != current_counts.get(d)
                or wanted_hashes.get(d) != current_hashes.get(d)
            ]
            for doc_id in remove_docs:
                rowids = [r[0] for r in dst.execute(
                    "SELECT rowid FROM indexed_chunks WHERE doc_id=?", (doc_id,)
                )]
                for rowid in rowids:
                    dst.execute("DELETE FROM chunk_fts WHERE rowid=?", (rowid,))
                dst.execute("DELETE FROM indexed_chunks WHERE doc_id=?", (doc_id,))
                dst.execute("DELETE FROM chunk_lengths WHERE doc_id=?", (doc_id,))
                dst.execute("DELETE FROM term_postings WHERE doc_id=?", (doc_id,))
            add_docs = [
                d for d, n in wanted.items()
                if n > 0 and (current_counts.get(d) != n or wanted_hashes.get(d) != current_hashes.get(d))
            ]
            for doc_id in add_docs:
                for r in src.execute(
                    "SELECT id,doc_id,text,summary,keywords,search_text FROM chunks WHERE doc_id=?",
                    (doc_id,),
                ):
                    token_list = _tokens(_text_for(r))
                    tokens = " ".join(token_list)
                    cur = dst.execute(
                        "INSERT INTO chunk_fts(tokens,doc_id,chunk_id) VALUES (?,?,?)",
                        (tokens, doc_id, r["id"]),
                    )
                    dst.execute(
                        "INSERT INTO indexed_chunks(chunk_id,doc_id,rowid,source_hash) VALUES (?,?,?,?)",
                        (r["id"], doc_id, cur.lastrowid, _source_hash(r)),
                    )
                    dst.execute(
                        "INSERT INTO chunk_lengths(chunk_id,doc_id,length) VALUES (?,?,?)",
                        (r["id"], doc_id, len(token_list)),
                    )
                    counts: dict[str, int] = {}
                    for term in token_list:
                        counts[term] = counts.get(term, 0) + 1
                    dst.executemany(
                        "INSERT INTO term_postings(term,chunk_id,doc_id,tf) VALUES (?,?,?,?)",
                        [(term, r["id"], doc_id, tf) for term, tf in counts.items()],
                    )
            # Read the signature after the read transaction, not before it,
            # so a concurrent commit during synchronisation triggers a new
            # incremental pass on the following request.
            dst.execute(
                "INSERT OR REPLACE INTO lexical_meta(k,v) VALUES ('source_signature',?)",
                (_source_signature(self.source),),
            )
            dst.commit()
            count = dst.execute("SELECT COUNT(*) FROM indexed_chunks").fetchone()[0]
            return count > 0
        except Exception:
            return False
        finally:
            if dst is not None:
                dst.close()
            if src is not None:
                src.close()

    def top(self, queries: Iterable[str], k: int = 30,
            doc_ids: set[str] | None = None) -> dict[str, list[tuple[str, float]]]:
        """Recompute the exact k1=1.5, b=0.75 BM25 ranking from postings.

        ``term_postings`` stores raw term frequencies and ``chunk_lengths``
        stores the unnormalised document lengths.  SQL computes both
        corpus-wide document frequency and the original per-posting weight for
        each term.  Consequently there is no lossy candidate-pool truncation.
        """
        if not self.path.exists():
            return {}
        out: dict[str, list[tuple[str, float]]] = {}
        con = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        try:
            n_docs = int(con.execute("SELECT COUNT(*) FROM indexed_chunks").fetchone()[0])
            avgdl = float(con.execute("SELECT AVG(length) FROM chunk_lengths").fetchone()[0] or 1.0)
            corpus_n = n_docs
            corpus_avgdl = avgdl
            if doc_ids is not None:
                placeholders = ",".join("?" for _ in doc_ids)
                if not doc_ids:
                    return {query: [] for query in queries}
                corpus_n = int(con.execute(
                    f"SELECT COUNT(*) FROM indexed_chunks WHERE doc_id IN ({placeholders})",
                    tuple(doc_ids),
                ).fetchone()[0])
                corpus_avgdl = float(con.execute(
                    f"SELECT AVG(length) FROM chunk_lengths WHERE doc_id IN ({placeholders})",
                    tuple(doc_ids),
                ).fetchone()[0] or 1.0)
            for query in queries:
                terms = list(dict.fromkeys(_tokens(query)))
                if not terms:
                    out[query] = []
                    continue
                acc: dict[str, float] = {}
                for term in terms:
                    scope_sql = ""
                    params: list[Any] = [max(1.0, corpus_avgdl), term]
                    if doc_ids is not None:
                        scope_sql = (
                            f" AND p.chunk_id IN (SELECT chunk_id FROM indexed_chunks "
                            f"WHERE doc_id IN ({','.join('?' for _ in doc_ids)}))"
                        )
                        params.extend(tuple(doc_ids))
                    rows = con.execute(
                        f"""
                        SELECT p.chunk_id,
                               (tf * 2.5) /
                               (tf + 1.5 * (0.25 + 0.75 * max(l.length, 1) / ?))
                        FROM term_postings p
                        JOIN chunk_lengths l ON l.chunk_id=p.chunk_id
                        WHERE p.term=?{scope_sql}
                        """,
                        params,
                    ).fetchall()
                    df = len(rows)
                    if not df:
                        continue
                    idf = math.log(1 + (corpus_n - df + 0.5) / (df + 0.5))
                    for cid, base in rows:
                        acc[cid] = acc.get(cid, 0.0) + idf * float(base)
                out[query] = sorted(acc.items(), key=lambda x: -x[1])[:k]
        finally:
            con.close()
        return out
