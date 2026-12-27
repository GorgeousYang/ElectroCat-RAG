from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

_DOI_URL_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.I)

_SI_ALIASES = frozenset({
    "si", "supporting information", "supplementary", "supplementary information",
    "supporting info", "补充材料", "支撑材料", "附件",
})

_KNOWN_PARAM_FUNCTIONALS = (
    "r2SCAN", "BEEF-vdW", "optB86b-vdW", "optPBE-vdW", "vdW-DF2", "vdW-DF",
    "revPBE", "RPBE", "PBE0", "PBE+U", "DFT+U", "HSE06", "B3LYP", "BLYP",
    "PW91", "TPSS", "M06-2X", "SCAN", "PBE",
)
_KNOWN_PARAM_SOFTWARE = (
    "Quantum ESPRESSO", "DeePMD-kit", "DeePMD", "CASTEP", "DMol3",
    "Gaussian 16", "Gaussian 09", "Gaussian 03", "Gaussian 98", "Gaussian",
    "CP2K", "GPAW", "JDFTx", "VASP", "ORCA", "MACE", "NequIP", "LAMMPS", "ASE",
)
_KNOWN_PARAM_SOLVATION = (
    "VASPsol++", "VASPsol", "Solvated Jellium", "SJM", "CANDLE", "Environ", "SCCM",
    "explicit water", "explicit solvent", "implicit solvation", "continuum solvation",
)
_KNOWN_PARAM_DISPERSION = (
    "DFT-D4", "DFT-D3(BJ)", "DFT-D3BJ", "DFT-D3-BJ", "DFT-D3",
    "PBE-D3(BJ)", "PBE-D3", "RPBE-D3", "D3(BJ)", "D3-BJ", "D3BJ",
    "TS-vdW", "TS/HI", "MBD", "D3", "D4",
)
_KNOWN_PARAM_REFS = ("Ag/AgCl", "Fc+/Fc", "RHE", "SHE", "NHE", "SCE", "PZC")
_KNOWN_ASCII_NOISE = frozenset({
    "which", "papers", "paper", "articles", "article", "using", "used", "with", "that",
    "have", "from", "about", "what", "list", "show", "many", "count", "stat", "stats",
    "cutoff", "energy", "kpoint", "kpoints", "mesh", "water", "layer", "layers",
    "molecule", "molecules", "vacuum", "functional", "dispersion", "potential",
    "solvation", "software", "model", "models", "method", "methods", "dft", "aimd",
    "co2rr", "co2", "ev", "ry", "ha", "nm", "angstrom", "vs", "and", "or", "the",
    "in", "on", "of", "for", "to", "is", "are", "how", "all", "only", "explicit",
    "implicit", "continuum", "solvent", "gamma", "monkhorst", "pack", "correction",
    "electrode", "reference", "coordination", "shell", "hydration", "thickness",
    "bilayer", "bilayers", "level", "grid", "slab", "cell", "supercell",
})

_FACET_CHECK_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Cu|Au|Ag|Pt|Pd|Ni|Sn|Ir|Rh|Fe|Co|Zn|Bi|In|Ru|Mo|W|Ti)\s*\(\d{3,4}\)",
    re.I,
)
_CUTOFF_QUERY_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*(eV|Ry|Ha)(?![A-Za-z0-9])", re.I)


def _norm_doi(val: str | None) -> str:
    return _DOI_URL_RE.sub("", str(val or "").strip()).strip().rstrip(".,;)")


def _build_locator(
    *,
    path_str: str | None,
    text_source: str | None,
    page: int | None,
    section: str | None,
) -> dict[str, Any]:
    ts = (text_source or "").lower()
    ext = Path(path_str).suffix.lower() if path_str else ""
    p = page
    if ext == ".docx" or "docx" in ts:
        return {
            "type": "docx_chunk",
            "value": p,
            "label": f"DOCX 第 {p if p is not None else '—'} 段（约3500字切片，非Word页码）",
        }
    if ts == "pmc_xml" or ext == ".xml":
        sec = (section or "").strip() or "正文"
        return {"type": "xml_section", "value": sec, "label": f"XML 章节：{sec}"}
    if ts == "ocr":
        return {"type": "ocr_pdf_page", "value": p, "label": f"OCR PDF 第 {p if p is not None else '—'} 页"}
    if ext in {".txt", ".md"} or ts in {"text", "markdown", "si_txt"}:
        return {"type": "text_chunk", "value": p, "label": f"文本第 {p if p is not None else '—'} 段"}
    return {"type": "pdf_page", "value": p, "label": f"PDF 第 {p if p is not None else '—'} 页"}


class Store:
    @property
    def package_root(self) -> Path:
        return getattr(self, "root_override", self.db_path.resolve().parent.parent)

    def resolve_doc_path(self, value: Any) -> str | None:
        if not value:
            return None
        raw = str(value).replace("\\", "/")
        if raw.startswith(("personal/objects/", "library/objects/")):
            from ..maintenance.runtime import HOME
            target = (HOME / raw).resolve()
            return str(target) if target.is_relative_to(HOME) else None
        if raw.startswith("data/"):
            return str(self.package_root / raw)
        marker = "/data/"
        idx = raw.find(marker)
        if idx >= 0 and raw[:1].isalpha() and raw[1:2] == ":":
            return str(self.package_root / raw[idx + 1 :])
        if raw.startswith("work/"):
            sibling = self.package_root.parent / raw
            if sibling.is_file():
                return str(sibling)
        return str(value)

    def __init__(self, db_path: str | Path, *, readonly: bool = False,
                 check_same_thread: bool = True):
        self.db_path = Path(db_path)
        self.readonly = readonly
        if readonly:
            uri = self.db_path.resolve().as_uri() + "?mode=ro"
            self.con = sqlite3.connect(uri, uri=True, check_same_thread=check_same_thread)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.con = sqlite3.connect(str(self.db_path), check_same_thread=check_same_thread)
        self.con.row_factory = sqlite3.Row
        if not readonly:
            self._init()

    def _init(self) -> None:
        self.con.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                id TEXT PRIMARY KEY, title TEXT, doi TEXT, doc_type TEXT,
                path TEXT, parse_quality TEXT, year INTEGER, content_sha256 TEXT,
                authors TEXT, journal TEXT,
                source_url TEXT, source_channel TEXT, license TEXT,
                retrieved_at TEXT, version TEXT, identity_check TEXT,
                is_canonical INTEGER DEFAULT 1, is_preprint INTEGER DEFAULT 0,
                has_dft INTEGER DEFAULT 0, has_si INTEGER DEFAULT 0,
                si_files_json TEXT DEFAULT '[]',
                local_file_version TEXT DEFAULT 'unverified',
                file_doi_detected TEXT DEFAULT '',
                doi_mismatch INTEGER DEFAULT 0,
                si_meta_json TEXT DEFAULT '{}',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, doc_id TEXT, parent_id TEXT, text TEXT,
                page INTEGER, section TEXT, is_si INTEGER DEFAULT 0,
                bbox TEXT, embedding TEXT, embedding_backend TEXT,
                summary TEXT, questions TEXT, keywords TEXT, search_text TEXT,
                text_source TEXT DEFAULT 'pdf_text',
                chunk_index INTEGER DEFAULT 0, is_reference INTEGER DEFAULT 0,
                source_path TEXT DEFAULT '',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_si_idx ON chunks(doc_id, is_si, chunk_index);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_si_src_idx ON chunks(doc_id, is_si, source_path, chunk_index);
            CREATE TABLE IF NOT EXISTS params (
                id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, field TEXT,
                value TEXT, unit TEXT, ref_electrode TEXT,
                source_page INTEGER, source_block_id TEXT,
                is_si INTEGER DEFAULT 0, verified INTEGER DEFAULT 0, quote TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_params_field_doc ON params(field, doc_id);
            CREATE TABLE IF NOT EXISTS query_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT, query TEXT, mode TEXT,
                rewritten TEXT, filters TEXT, confidence TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS ingest_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT,
                result TEXT, reasons TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                tokens, chunk_id UNINDEXED, doc_id UNINDEXED,
                doc_type UNINDEXED, is_si UNINDEXED, is_reference UNINDEXED,
                tokenize='ascii'
            );
            """
        )
        # Forward migrations for older DBs
        dcols = {r[1] for r in self.con.execute("PRAGMA table_info(docs)").fetchall()}
        for name, typ in (
            ("content_sha256", "TEXT"), ("authors", "TEXT"), ("journal", "TEXT"),
            ("source_url", "TEXT"), ("source_channel", "TEXT"), ("license", "TEXT"),
            ("retrieved_at", "TEXT"), ("version", "TEXT"), ("identity_check", "TEXT"),
            ("is_canonical", "INTEGER DEFAULT 1"), ("is_preprint", "INTEGER DEFAULT 0"),
            ("has_dft", "INTEGER DEFAULT 0"), ("has_si", "INTEGER DEFAULT 0"),
            ("si_files_json", "TEXT DEFAULT '[]'"),
            ("local_file_version", "TEXT DEFAULT 'unverified'"),
            ("file_doi_detected", "TEXT DEFAULT ''"),
            ("doi_mismatch", "INTEGER DEFAULT 0"),
            ("si_meta_json", "TEXT DEFAULT '{}'"),
        ):
            if name not in dcols:
                self.con.execute(f"ALTER TABLE docs ADD COLUMN {name} {typ}")
        ccols = {r[1] for r in self.con.execute("PRAGMA table_info(chunks)").fetchall()}
        for name, typ in (
            ("bbox", "TEXT"), ("search_text", "TEXT"), ("embedding_backend", "TEXT"),
            ("text_source", "TEXT"), ("chunk_index", "INTEGER DEFAULT 0"),
            ("is_reference", "INTEGER DEFAULT 0"), ("source_path", "TEXT DEFAULT ''"),
        ):
            if name not in ccols:
                self.con.execute(f"ALTER TABLE chunks ADD COLUMN {name} {typ}")
        pcols = {r[1] for r in self.con.execute("PRAGMA table_info(params)").fetchall()}
        for name, typ in (("quote", "TEXT"), ("ref_electrode", "TEXT"), ("is_si", "INTEGER DEFAULT 0")):
            if name not in pcols:
                self.con.execute(f"ALTER TABLE params ADD COLUMN {name} {typ}")
        self.con.commit()

    def _doc_columns_present(self) -> set[str]:
        return {r[1] for r in self.con.execute("PRAGMA table_info(docs)").fetchall()}

    def upsert_doc(self, doc_id: str, **kw: Any) -> None:
        if self.readonly:
            raise PermissionError("Store is opened in read-only mode.")
        cols = ["id", *kw.keys()]
        vals = [doc_id, *kw.values()]
        q = (
            f"INSERT INTO docs ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)}) "
            f"ON CONFLICT(id) DO UPDATE SET " + ",".join(f"{k}=excluded.{k}" for k in kw)
        )
        self.con.execute(q, vals)
        self.con.commit()

    def replace_chunks(self, doc_id: str, chunks: list[dict[str, Any]], *, is_si_only: bool = False) -> None:
        if self.readonly:
            raise PermissionError("Store is opened in read-only mode.")
        if is_si_only:
            self.con.execute("DELETE FROM chunks WHERE doc_id=? AND is_si=1", (doc_id,))
        else:
            self.con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        rows = []
        for idx, c in enumerate(chunks):
            rows.append((
                c["id"], doc_id, c.get("parent_id", ""), c["text"], int(c.get("page", 1) or 1),
                c.get("section", ""), int(c.get("is_si", 0)),
                json.dumps(c.get("embedding", [])) if c.get("embedding") else "",
                c.get("summary", ""),
                json.dumps(c.get("questions", [])), json.dumps(c.get("keywords", [])),
                json.dumps(c.get("bbox")), c.get("search_text", ""),
                c.get("embedding_backend", "fts5"),
                c.get("text_source") or "pdf_text",
                int(c.get("chunk_index", idx)),
                int(c.get("is_reference", 0)),
                c.get("source_path", ""),
            ))
        self.con.executemany(
            "INSERT INTO chunks (id,doc_id,parent_id,text,page,section,is_si,embedding,summary,questions,"
            "keywords,bbox,search_text,embedding_backend,text_source,chunk_index,is_reference,source_path) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.con.commit()
        self.sync_fts_for_doc(doc_id)

    def sync_fts_for_doc(self, doc_id: str) -> None:
        if self.readonly:
            return
        from ..retrieval.tokenizer import tokenize

        doc = self.con.execute("SELECT title, year, doc_type, is_canonical FROM docs WHERE id=?", (doc_id,)).fetchone()
        self.con.execute("DELETE FROM chunks_fts WHERE doc_id=?", (doc_id,))
        if not doc or not doc["is_canonical"]:
            self.con.commit()
            return
        title = doc["title"] or ""
        year = doc["year"] or ""
        dtype = doc["doc_type"] or "paper"
        fts_rows = []
        for c in self.con.execute(
            "SELECT id, text, section, is_si, is_reference FROM chunks WHERE doc_id=?",
            (doc_id,),
        ):
            si_tag = " SI" if c["is_si"] else ""
            sec = c["section"] or ""
            ctx = f"[Title: {title} | Year: {year} | Type: {dtype}{si_tag} | Section: {sec}] {c['text'] or ''}"
            toks = " ".join(tokenize(ctx))
            fts_rows.append((toks, c["id"], doc_id, dtype, int(c["is_si"] or 0), int(c["is_reference"] or 0)))
        if fts_rows:
            self.con.executemany(
                "INSERT INTO chunks_fts(tokens,chunk_id,doc_id,doc_type,is_si,is_reference) VALUES (?,?,?,?,?,?)",
                fts_rows,
            )
        self.con.commit()

    def doc_state(self, doc_id: str) -> dict[str, Any] | None:
        row = self.con.execute(
            "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id) AS n_chunks FROM docs d WHERE d.id=?",
            (doc_id,),
        ).fetchone()
        return dict(row) if row else None

    def _hydrate_row(self, r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        raw_sp = (d.get("source_path") or "").replace("\\", "/")
        d["_raw_source_path"] = raw_sp
        eff_path = raw_sp or d.get("path")
        d["resolved_path"] = self.resolve_doc_path(eff_path)
        d["path"] = d["resolved_path"]
        raw_bbox = d.get("bbox")
        try:
            d["bbox"] = json.loads(raw_bbox) if isinstance(raw_bbox, str) and raw_bbox else None
        except Exception:
            d["bbox"] = None

        # Work identity & file-level version attribution (F03/F04)
        raw_doi = (d.get("doi") or "").strip()
        work_doi = raw_doi if raw_doi.startswith("10.") else None
        work_id = raw_doi or d.get("doc_id") or ""
        local_ver = d.get("local_file_version") or ("preprint" if d.get("is_preprint") else "unverified")
        file_doi = (d.get("file_doi_detected") or "").strip()
        doi_mismatch = bool(d.get("doi_mismatch"))
        is_si = bool(d.get("is_si"))

        d["work_id"] = work_id
        d["work_doi"] = work_doi
        d["evidence_file"] = Path(eff_path).name if eff_path else ""
        d["evidence_role"] = "supporting_information" if is_si else "main_text"
        d["local_file_version"] = local_ver
        d["file_doi_detected"] = file_doi
        d["doi_mismatch"] = doi_mismatch

        si_meta_raw = d.pop("si_meta_json", None)
        if is_si:
            si_entry: dict[str, Any] = {}
            if si_meta_raw:
                try:
                    si_map = json.loads(si_meta_raw)
                    si_entry = si_map.get(raw_sp) or {}
                except Exception:
                    si_entry = {}
            ev_ver = si_entry.get("evidence_version") or "unverified"
            assoc_doi = si_entry.get("associated_doi") or work_doi
            ver_match = si_entry.get("version_match") or (
                "mismatch_risk" if local_ver == "preprint" else "unverified"
            )
            d["evidence_version"] = ev_ver
            d["associated_doi"] = assoc_doi
            d["version_match"] = ver_match
        else:
            d["evidence_version"] = local_ver
            d["associated_doi"] = file_doi or work_doi
            d["version_match"] = (
                "mismatch" if doi_mismatch else ("matched" if local_ver == "publisher" else "unverified")
            )

        warnings_list: list[str] = []
        if doi_mismatch:
            warnings_list.append(
                f"本地正文检测 DOI ({file_doi}) 与登记 DOI ({work_doi or work_id}) 不一致，引用前请核对原文件版本"
            )
        if local_ver == "preprint":
            warnings_list.append("本地正文为预印本版本，页码或参数可能与期刊正式版存在差异")
        elif local_ver == "accepted_manuscript":
            warnings_list.append("本地正文为同行评审接收稿（Accepted Manuscript / Post-print），页码可能与排版终版不同")
        if is_si and d["version_match"] == "mismatch_risk":
            warnings_list.append("当前正文为预印本而存在附挂 SI，请核对 SI 是否对应同一发表版本")
        elif is_si and d["version_match"] == "unverified":
            warnings_list.append("SI 文件与正文发表版本的对应关系尚未人工核实，引用前请核对附件首页")
        d["version_warning"] = "；".join(warnings_list) if warnings_list else ""

        d["locator"] = _build_locator(
            path_str=eff_path,
            text_source=d.get("text_source"),
            page=d.get("page"),
            section=d.get("section"),
        )
        # Clean NUL bytes just in case
        if isinstance(d.get("text"), str) and "\x00" in d["text"]:
            d["text"] = d["text"].replace("\x00", "")

        d.pop("embedding", None)
        d.pop("search_text", None)
        d.pop("questions", None)
        d.pop("keywords", None)
        return d

    def fts_search(
        self,
        query: str,
        limit: int = 40,
        *,
        doc_types: set[str] | None = None,
        include_si: bool = True,
        include_preprints: bool = True,
        only_computational: bool = False,
        include_references: bool = False,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        from ..retrieval.tokenizer import fts_query_tokens

        toks = fts_query_tokens(query, max_tokens=28)
        if not toks:
            return []
        match_expr = " OR ".join(f'"{t}"' for t in toks)
        where = ["chunks_fts MATCH ?"]
        params: list[Any] = [match_expr]
        if not include_references:
            where.append("f.is_reference = 0")
        if not include_si:
            where.append("f.is_si = 0")
        if doc_types is not None:
            if not doc_types:
                return []
            where.append(f"f.doc_type IN ({','.join('?' for _ in doc_types)})")
            params.extend(sorted(doc_types))
        join_docs = bool(
            not include_preprints
            or only_computational
            or (filters and any(k in filters for k in ("year", "doi")))
        )
        if filters:
            if "doc_id" in filters and filters["doc_id"] is not None:
                where.append("f.doc_id = ?")
                params.append(str(filters["doc_id"]))
            if "doc_type" in filters and filters["doc_type"] is not None:
                where.append("f.doc_type = ?")
                params.append(str(filters["doc_type"]))
            if "is_si" in filters:
                where.append("f.is_si = ?")
                params.append(int(bool(filters["is_si"])))
        sql = "SELECT f.chunk_id, -bm25(chunks_fts) AS score FROM chunks_fts f "
        if join_docs:
            sql += "JOIN docs d ON d.id = f.doc_id "
            if not include_preprints:
                where.append("COALESCE(d.is_preprint, 0) = 0")
            if only_computational:
                where.append("(f.doc_type = 'paper' AND COALESCE(d.has_dft, 0) = 1)")
            if filters and "year" in filters:
                where.append("d.year = ?")
                params.append(int(filters["year"]))
            if filters and "doi" in filters:
                nd = _norm_doi(str(filters["doi"]))
                where.append("LOWER(d.doi) = LOWER(?)")
                params.append(nd)
        sql += "WHERE " + " AND ".join(where) + " ORDER BY score DESC LIMIT ?"
        params.append(int(limit))
        try:
            rows = self.con.execute(sql, params).fetchall()
            if getattr(self, "has_personal", False):
                mine_sql = sql.replace("FROM chunks_fts f", "FROM mine.chunks_fts f").replace("WHERE chunks_fts MATCH", "WHERE f.chunk_id NOT IN (SELECT id FROM duplicates) AND chunks_fts MATCH")
                extra = self.con.execute(mine_sql, params).fetchall()
                rows = sorted(rows + extra, key=lambda row: -row[1])[:limit]
            return [(r[0], float(r[1])) for r in rows]
        except sqlite3.OperationalError:
            return []

    def _chunk_select_sql(self) -> str:
        dcols = self._doc_columns_present()
        opt = []
        for col, default in (
            ("local_file_version", "'unverified'"),
            ("file_doi_detected", "''"),
            ("doi_mismatch", "0"),
            ("si_meta_json", "'{}'"),
        ):
            opt.append(f"d.{col}" if col in dcols else f"{default} AS {col}")
        return (
            "SELECT c.id, c.doc_id, c.parent_id, c.text, c.page, c.section, c.is_si, "
            "c.bbox, c.text_source, c.chunk_index, c.is_reference, c.source_path, "
            "d.title, d.doi, d.doc_type, d.parse_quality, d.path, "
            "d.authors, d.journal, d.year, d.source_url, d.source_channel, "
            "d.license, d.retrieved_at, d.is_preprint, d.has_dft, d.has_si, "
            + ", ".join(opt)
            + " FROM chunks c LEFT JOIN docs d ON d.id = c.doc_id "
        )

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        base = self._chunk_select_sql()
        for i in range(0, len(chunk_ids), 400):
            batch = chunk_ids[i : i + 400]
            ph = ",".join("?" for _ in batch)
            rows = self.con.execute(f"{base} WHERE c.id IN ({ph})", batch).fetchall()
            for r in rows:
                out[r["id"]] = self._hydrate_row(r)
        return out

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return self.get_chunks_by_ids([chunk_id]).get(chunk_id)

    def get_chunk_with_window(self, chunk_id: str, window: int = 0) -> dict[str, Any] | None:
        target = self.get_chunk(chunk_id)
        if not target:
            return None
        window = max(0, min(int(window or 0), 3))
        if window == 0:
            target.pop("_raw_source_path", None)
            return {"target": target, "prev_chunks": [], "next_chunks": []}
        cidx = int(target.get("chunk_index") or 0)
        raw_sp = target.get("_raw_source_path") or ""
        is_si_int = int(bool(target.get("is_si")))
        base = self._chunk_select_sql()
        rows = self.con.execute(
            f"""
            {base}
            WHERE c.doc_id = ? AND c.is_si = ?
              AND COALESCE(REPLACE(c.source_path, '\\', '/'), '') = ?
              AND c.chunk_index BETWEEN ? AND ?
            ORDER BY c.chunk_index ASC
            """,
            (target["doc_id"], is_si_int, raw_sp, cidx - window, cidx + window),
        ).fetchall()
        prev_c, next_c = [], []
        for r in rows:
            hr = self._hydrate_row(r)
            # Hard guard: never bleed across doc_id, is_si, or source_path
            if (
                hr["doc_id"] != target["doc_id"]
                or bool(hr.get("is_si")) != bool(target.get("is_si"))
                or hr.get("_raw_source_path", "") != raw_sp
            ):
                continue
            hr.pop("_raw_source_path", None)
            idx = int(hr.get("chunk_index") or 0)
            if idx < cidx:
                prev_c.append(hr)
            elif idx > cidx:
                next_c.append(hr)
        target.pop("_raw_source_path", None)
        return {"target": target, "prev_chunks": prev_c, "next_chunks": next_c}

    def read_paper(
        self,
        doc_id: str,
        *,
        section: str | None = None,
        page: int | None = None,
        is_si: bool | None = None,
        source_file: str | None = None,
        query: str | None = None,
        offset: int = 0,
        limit: int = 10,
    ) -> dict[str, Any]:
        raw_id = _norm_doi(doc_id)
        dcols = self._doc_columns_present()
        # Two-step priority: exact doc_id / registered DOI FIRST; file_doi_detected only as fallback!
        doc = self.con.execute(
            "SELECT * FROM docs WHERE id = ? OR LOWER(doi) = LOWER(?) ORDER BY is_canonical DESC LIMIT 1",
            (doc_id.strip(), raw_id),
        ).fetchone()
        if not doc and "file_doi_detected" in dcols:
            doc = self.con.execute(
                "SELECT * FROM docs WHERE file_doi_detected <> '' AND LOWER(file_doi_detected) = LOWER(?) "
                "ORDER BY is_canonical DESC LIMIT 1",
                (raw_id,),
            ).fetchone()
        if not doc:
            return {"error": f"doc not found: {doc_id}"}
        d = dict(doc)
        real_id = d["id"]
        raw_doi = (d.get("doi") or "").strip()
        work_doi = raw_doi if raw_doi.startswith("10.") else None
        work_id = raw_doi or real_id
        d["resolved_path"] = self.resolve_doc_path(d.get("path"))
        try:
            si_files = json.loads(d.get("si_files_json") or "[]")
        except Exception:
            si_files = []
        try:
            si_meta = json.loads(d.get("si_meta_json") or "{}")
        except Exception:
            si_meta = {}
        local_ver = d.get("local_file_version") or ("preprint" if d.get("is_preprint") else "unverified")

        # Handle section aliases like "SI" / "Supporting Information"
        if section and section != "__outline__":
            if section.strip().lower() in _SI_ALIASES:
                is_si = True
                section = None

        limit = max(1, min(int(limit or 10), 25))
        offset = max(0, int(offset or 0))

        if section == "__outline__":
            secs = self.con.execute(
                """
                SELECT is_si, COALESCE(NULLIF(source_path, ''), '') AS source_path,
                       COALESCE(NULLIF(section, ''), '(untitled)') AS sec,
                       COUNT(*) AS n_chunks, MIN(page) AS min_page, MAX(page) AS max_page
                FROM chunks WHERE doc_id = ?
                GROUP BY is_si, source_path, sec
                ORDER BY is_si ASC, source_path ASC, min_page ASC, MIN(chunk_index) ASC
                """,
                (real_id,),
            ).fetchall()
            si_counts = {
                r["source_path"].replace("\\", "/"): r["n"]
                for r in self.con.execute(
                    "SELECT source_path, COUNT(*) AS n FROM chunks WHERE doc_id=? AND is_si=1 GROUP BY source_path",
                    (real_id,),
                ).fetchall()
            }
            si_entries = []
            for p in si_files:
                np_key = str(p).replace("\\", "/")
                sm = si_meta.get(np_key) or {}
                si_entries.append({
                    "file_name": Path(np_key).name,
                    "source_path": np_key,
                    "resolved_path": self.resolve_doc_path(p),
                    "n_chunks": si_counts.get(np_key, 0),
                    "evidence_version": sm.get("evidence_version", "unverified"),
                    "associated_doi": sm.get("associated_doi", work_doi),
                    "version_match": sm.get("version_match", "mismatch_risk" if local_ver == "preprint" else "unverified"),
                })
            return {
                "doc": {
                    "doc_id": real_id,
                    "work_id": work_id,
                    "work_doi": work_doi,
                    "title": d.get("title"),
                    "doi": d.get("doi"),
                    "year": d.get("year"),
                    "journal": d.get("journal"),
                    "authors": d.get("authors"),
                    "doc_type": d.get("doc_type"),
                    "is_preprint": bool(d.get("is_preprint")),
                    "local_file_version": local_ver,
                    "file_doi_detected": d.get("file_doi_detected") or "",
                    "doi_mismatch": bool(d.get("doi_mismatch")),
                    "has_dft": bool(d.get("has_dft")),
                    "has_si": bool(d.get("has_si")),
                    "pdf_path": d["resolved_path"],
                    "si_files": si_entries,
                    "si_note": "" if si_entries else "本库仅收录该文正文，未含 SI（不代表原文无补充材料）",
                },
                "outline": [dict(s) for s in secs],
            }

        # Optional in-doc full-chunk query (ignores section/params labels; filters before truncation; paginates!)
        if query and query.strip():
            from ..retrieval.search import load_config
            from ..retrieval.tokenizer import normalize_chem
            from ..retrieval.vector_index import VectorIndex

            q_str = query.strip()
            cfg = load_config(self.package_root)
            f_dict: dict[str, Any] = {"doc_id": real_id}
            if is_si is not None:
                f_dict["is_si"] = bool(is_si)
            bm25_hits = self.fts_search(
                q_str, limit=200, include_si=(is_si is not False),
                include_preprints=True, only_computational=False,
                include_references=False, filters=f_dict,
            )
            vidx = getattr(self, "index", None) or VectorIndex.get(self.package_root, cfg)
            vec_hits = (
                vidx.search(
                    [q_str], top_k=200, include_si=(is_si is not False),
                    include_preprints=True, only_computational=False,
                    doc_id_filter=real_id,
                    is_si_filter=(bool(is_si) if is_si is not None else None),
                )
                if vidx.dense_available
                else []
            )
            fused: dict[str, float] = {}
            rrf_k = float(cfg["retrieval"]["rrf_k"])
            for rank, (cid, _) in enumerate(bm25_hits, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (cid, _) in enumerate(vec_hits, start=1):
                fused[cid] = fused.get(cid, 0.0) + 0.7 / (rrf_k + rank)

            cand_ids = [cid for cid, _ in sorted(fused.items(), key=lambda x: -x[1])]
            hydrated = self.get_chunks_by_ids(cand_ids)
            filtered_ids = []
            sf_low = source_file.strip().lower() if source_file else ""
            for cid in cand_ids:
                row = hydrated.get(cid)
                if not row:
                    continue
                if page is not None and int(row.get("page") or 0) != int(page):
                    continue
                if sf_low and sf_low not in (row.get("evidence_file") or "").lower() and sf_low not in (row.get("_raw_source_path") or "").lower():
                    continue
                if section and section.strip().lower() not in (row.get("section") or "").lower():
                    continue
                filtered_ids.append(cid)

            rerank_k = min(len(filtered_ids), 40)
            top_ids = filtered_ids[:rerank_k]
            cjk_re = re.compile(r"[\u4e00-\u9fff]+")
            clean_rq = re.sub(r"\s+", " ", cjk_re.sub(" ", normalize_chem(q_str))).strip()
            ascii_toks = [t for t in re.findall(r"[A-Za-z0-9_]+", clean_rq) if len(t) >= 2]
            rr_scores = None
            if len(ascii_toks) >= 2 and vidx.rerank_available and top_ids:
                rr_texts = [
                    re.sub(r"\s+", " ", cjk_re.sub(" ", f"{hydrated[cid].get('title', '')} | {hydrated[cid].get('section', '')}\n{(hydrated[cid].get('text') or '')[:1400]}")).strip()
                    for cid in top_ids
                ]
                rr_scores = vidx.rerank(clean_rq, rr_texts)
            if rr_scores is not None:
                ranked = sorted(zip(top_ids, rr_scores), key=lambda x: (-round(float(x[1]), 6), x[0]))
                if len(filtered_ids) > rerank_k:
                    rest = sorted(((cid, fused.get(cid, 0.0)) for cid in filtered_ids[rerank_k:]), key=lambda x: (-round(float(x[1]), 6), x[0]))
                    ranked.extend(rest)
            else:
                ranked = sorted(((cid, fused.get(cid, 0.0)) for cid in filtered_ids), key=lambda x: (-round(float(x[1]), 6), x[0]))
            page_slice = ranked[offset : offset + limit]
            out_chunks = []
            for cid, sc in page_slice:
                row = hydrated[cid]
                row.pop("_raw_source_path", None)
                row["score"] = round(float(sc), 4)
                row["block_id"] = row["id"]
                out_chunks.append(row)
            return {
                "doc_id": real_id,
                "work_id": work_id,
                "work_doi": work_doi,
                "title": d.get("title"),
                "doi": d.get("doi"),
                "local_file_version": local_ver,
                "query": q_str,
                "total_matching": len(filtered_ids),
                "offset": offset,
                "has_more": (offset + len(out_chunks)) < len(filtered_ids),
                "count": len(out_chunks),
                "chunks": out_chunks,
                "note": "文档内全块级检索（正文 + 全部附挂 SI，不依赖 section 或 params 标签）。",
            }

        where = ["c.doc_id = ?"]
        params: list[Any] = [real_id]
        if is_si is not None:
            where.append("c.is_si = ?")
            params.append(int(bool(is_si)))
        if page is not None:
            where.append("c.page = ?")
            params.append(int(page))
        if source_file:
            where.append("LOWER(c.source_path) LIKE ?")
            params.append(f"%{source_file.strip().lower()}%")
        if section:
            where.append("LOWER(c.section) LIKE ?")
            params.append(f"%{section.strip().lower()}%")

        total_matching = int(self.con.execute(
            f"SELECT COUNT(*) FROM chunks c WHERE {' AND '.join(where)}",
            params,
        ).fetchone()[0])

        base = self._chunk_select_sql()
        rows = self.con.execute(
            f"""
            {base}
            WHERE {' AND '.join(where)}
            ORDER BY c.is_si ASC, c.source_path ASC, c.chunk_index ASC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()
        out_chunks = []
        for r in rows:
            hr = self._hydrate_row(r)
            hr.pop("_raw_source_path", None)
            hr["block_id"] = hr["id"]
            out_chunks.append(hr)
        return {
            "doc_id": real_id,
            "work_id": work_id,
            "work_doi": work_doi,
            "title": d.get("title"),
            "doi": d.get("doi"),
            "local_file_version": local_ver,
            "total_matching": total_matching,
            "offset": offset,
            "has_more": (offset + len(out_chunks)) < total_matching,
            "count": len(out_chunks),
            "chunks": out_chunks,
        }

    def add_param(
        self, doc_id: str, field: str, value: str, unit: str = "",
        page: int | None = None, block_id: str = "", verified: int = 0,
        quote: str = "", ref_electrode: str = "", is_si: int = 0,
    ) -> None:
        if self.readonly:
            raise PermissionError("Store is opened in read-only mode.")
        self.con.execute(
            "INSERT INTO params (doc_id,field,value,unit,ref_electrode,source_page,source_block_id,is_si,verified,quote) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (doc_id, field, value, unit, ref_electrode, page, block_id, int(is_si), verified, quote),
        )
        self.con.commit()

    def _compute_publisher_si_gaps(self, scope_where: list[str], scope_args: list[Any]) -> list[dict[str, Any]]:
        sql = (
            "SELECT CASE WHEN d.doi LIKE '10.%/%' THEN substr(d.doi, 1, instr(d.doi,'/')-1) "
            "ELSE substr(COALESCE(d.doi,'other'),1,6) END AS pfx, "
            "COUNT(*) AS total, SUM(COALESCE(d.has_si,0)) AS with_si "
            f"FROM docs d WHERE {' AND '.join(scope_where)} "
            "GROUP BY pfx HAVING total >= 15 AND with_si = 0 ORDER BY total DESC"
        )
        return [
            {"prefix": r["pfx"], "total_papers": int(r["total"]), "papers_with_si": int(r["with_si"])}
            for r in self.con.execute(sql, scope_args).fetchall()
        ]

    def _parse_param_query(
        self, query_text: str
    ) -> tuple[list[tuple[str, str, list[Any]]], list[tuple[str, list[Any]]], list[str], list[dict[str, Any]], str, list[str]]:
        """Fail-closed parser returning (tagged_param_clauses, doc_clauses, target_fields, parsed_ops, logic, unsupported).

        Each tagged_param_clause is (field_group, sql, args).
        """
        ql = query_text.strip()
        clauses: list[tuple[str, str, list[Any]]] = []
        doc_clauses: list[tuple[str, list[Any]]] = []
        target_fields: list[str] = []
        parsed_ops: list[dict[str, Any]] = []
        unsupported: list[str] = []
        consumed_spans: list[tuple[int, int]] = []

        # 0) Early strict rejection of unsupported math/negation/approx/slash shorthand
        if re.search(r"!=|≠|<>|不等于", ql):
            return [], [], [], [], "and", ["不支持不等于（≠/!=）条件；请澄清是要查“存在某条不等于该值的记录”还是“整篇论文未出现该值”"]
        if re.search(r"约(?:为|等于)?|大约|左右|≈|(?:^|[^\d.\s])\s*~\s*\d|(?<![A-Za-z])approx\w*|(?<![A-Za-z])around\b", ql, re.I):
            return [], [], [], [], "and", ["不支持模糊约数条件（约/≈/~/左右）；请给出明确数值或区间"]
        if re.search(r"不含|未用|不用|没有用|未使用|不使用|排除|不包含|不采用|未采用|不带|但非|而非|并非|(?<![A-Za-z])not\s+using\b|(?<![A-Za-z])without\b|(?<![\u4e00-\u9fff])非\s*(?:RPBE|PBE|VASPsol|VASP|DFT|D3|D4)", ql, re.I):
            return [], [], [], [], "and", ["否定条件（参数表仅含出现候选，无法证实论文未采用某参数）"]
        if re.search(r"\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?\s*(?:keV|eV|Ry|Ha|mV|V|Å|nm)\b", ql, re.I):
            return [], [], [], [], "and", ["不支持斜杠简写（如 400/500 eV）；请改写为“400 或 500 eV”或“400–500 eV”"]
        if re.search(r"(?<![A-Za-z])(?:PBE|RPBE|revPBE|SCAN|r2SCAN|VASPsol|BEEF-vdW|HSE06|B3LYP)\s*/\s*(?:PBE|RPBE|revPBE|SCAN|r2SCAN|VASPsol|BEEF-vdW|HSE06|B3LYP)(?![A-Za-z])", ql, re.I):
            return [], [], [], [], "and", ["不支持斜杠简写（如 PBE / RPBE）；请改写为“PBE 或 RPBE”"]

        cmp_pat = r"(大于等于|不低于|至少|>=|≥|不超过|不高于|小于等于|<=|≤|高于|大于|超过|>|低于|小于|<|等于|为|=)?"
        zh_nums = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
        non_cutoff_ctx = re.compile(
            r"(?:吸附能|能垒|活化能|自由能|过电位|结合能|反应能|带隙|费米能|功函数|电离能|反应热|生成热|"
            r"adsorption\s+energy|barrier|free\s+energy|binding\s+energy|overpotential|band\s*gap|work\s+function)",
            re.I,
        )

        def norm_op(raw_op: str | None) -> str:
            if not raw_op:
                return "="
            o = raw_op.strip()
            if o in ("大于等于", "不低于", "至少", ">=", "≥", "以上", "及以上"):
                return ">="
            if o in ("不超过", "不高于", "小于等于", "<=", "≤", "以下", "及以下"):
                return "<="
            if o in ("高于", "大于", "超过", ">"):
                return ">"
            if o in ("低于", "小于", "<"):
                return "<"
            return "="

        def mark_span(s: int, e: int) -> None:
            consumed_spans.append((s, e))

        def flip_op(op: str) -> str:
            return {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}[op]

        def norm_energy(val: float, raw_u: str) -> tuple[float, str]:
            ul = raw_u.lower()
            if ul == "kev":
                return val * 1000.0, "eV"
            if ul == "ev":
                return val, "eV"
            if ul == "ry":
                return val, "Ry"
            return val, "Ha"

        def norm_volt(val: float, raw_u: str) -> float:
            return val / 1000.0 if raw_u.lower() == "mv" else val

        def mark(m: re.Match) -> None:
            consumed_spans.append((m.start(), m.end()))

        def overlaps_span(s: int, e: int) -> bool:
            return any(not (e <= cs or s >= ce) for cs, ce in consumed_spans)

        def overlaps(m: re.Match) -> bool:
            return overlaps_span(m.start(), m.end())

        # 1) Unsupported crystal facet filter in params table
        for m in _FACET_CHECK_RE.finditer(ql):
            unsupported.append(m.group(0))
            mark(m)

        # 2) Explicit water thickness (0 extracted rows in current DB -> unsupported_conditions)
        for m in re.finditer(rf"{cmp_pat}\s*(\d+(?:\.\d+)?)\s*(Å|angstrom|nm)\s*(?:的)?(?:显式)?水(?:层|厚度)", ql, re.I):
            if overlaps(m):
                continue
            unsupported.append(m.group(0).strip() + "（当前参数表暂未抽取出水层厚度样本，请改用 search_kb 检索原文）")
            mark(m)

        # 3) Natural-language year filters (doc-level)
        for pat, op_sql, op_lbl in (
            (r"(\d{4})\s*年?\s*(?:及以前|或之前|或以前)", "d.year <= ? AND d.year > 0", "<="),
            (r"(\d{4})\s*年?\s*(?:以来|起|及以后|或之后|或以后)", "d.year >= ?", ">="),
            (r"(\d{4})\s*年?\s*(?:之前|以前|前)", "d.year < ? AND d.year > 0", "<"),
            (r"(\d{4})\s*年?\s*(?:之后|以后|后)", "d.year > ?", ">"),
            (r"(\d{4})\s*年", "d.year = ?", "="),
        ):
            for m in re.finditer(pat, ql):
                if overlaps(m):
                    continue
                yr = int(m.group(1))
                doc_clauses.append((op_sql, [yr]))
                parsed_ops.append({"field": "year", "op": op_lbl, "value": yr})
                mark(m)

        # 4a) Chained cutoff inequality (e.g. "400 eV < 截断能 < 500 eV" or "500 eV >= cutoff >= 400 eV")
        for m in re.finditer(
            r"(\d+(?:\.\d+)?)\s*(?:(keV|eV|Ry|Ha)\s*)?(<=|≤|<|>=|≥|>)\s*(?:截断能|cutoff|ENCUT)\s*(<=|≤|<|>=|≥|>)\s*(\d+(?:\.\d+)?)\s*(keV|eV|Ry|Ha)(?![A-Za-z0-9])",
            ql,
            re.I,
        ):
            if overlaps(m):
                continue
            lo_u = m.group(2) or m.group(6)
            v1, u1 = norm_energy(float(m.group(1)), lo_u)
            v2, u2 = norm_energy(float(m.group(5)), m.group(6))
            if u1 != u2:
                unsupported.append(m.group(0))
                mark(m)
                continue
            lop = flip_op(norm_op(m.group(3)))
            rop = norm_op(m.group(4))
            clauses.append((
                "cutoff",
                f"p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {lop} ? AND CAST(p.value AS REAL) {rop} ?",
                [u1, v1, v2],
            ))
            target_fields.append("cutoff")
            parsed_ops.append({"field": "cutoff", "op": "chain", "bounds": [[lop, v1], [rop, v2]], "unit": u1})
            mark(m)

        # 4b) Cutoff energy RANGE on a single row (e.g. 400–500 eV, 介于 400 到 500 eV)
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[–—\-~～到至]\s*(\d+(?:\.\d+)?)\s*(keV|eV|Ry|Ha)(?![A-Za-z0-9])", ql, re.I):
            if overlaps(m):
                continue
            left_ctx = ql[max(0, m.start() - 16) : m.start()]
            if non_cutoff_ctx.search(left_ctx):
                continue
            lo, canon_u = norm_energy(float(m.group(1)), m.group(3))
            hi, _ = norm_energy(float(m.group(2)), m.group(3))
            if lo > hi:
                lo, hi = hi, lo
            clauses.append((
                "cutoff",
                "p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) >= ? AND CAST(p.value AS REAL) <= ?",
                [canon_u, lo, hi],
            ))
            target_fields.append("cutoff")
            parsed_ops.append({"field": "cutoff", "op": "between", "value": [lo, hi], "unit": canon_u})
            mark(m)

        # 4b2) Reject negative cutoff/energy values not already consumed as part of a range
        for m in re.finditer(r"(?<![A-Za-z0-9])(?:−|-)\s*(\d+(?:\.\d+)?)\s*(keV|eV|Ry|Ha)(?![A-Za-z0-9])", ql, re.I):
            if overlaps(m):
                continue
            unsupported.append(m.group(0).strip() + "（截断能/能量条件不能为负值）")
            mark(m)

        # 4c) Shared-unit compound cutoff bounds with AND (e.g. "≥400 且 ≤500 eV", "大于400且小于500 eV")
        for m in re.finditer(
            rf"({cmp_pat})\s*(\d+(?:\.\d+)?)\s*(?:且|并且|和|&|\band\b)\s*({cmp_pat})\s*(\d+(?:\.\d+)?)\s*(keV|eV|Ry|Ha)(?![A-Za-z0-9])",
            ql,
            re.I,
        ):
            if overlaps(m):
                continue
            op1 = norm_op(m.group(2))
            op2 = norm_op(m.group(5))
            v1, u1 = norm_energy(float(m.group(3)), m.group(7))
            v2, _ = norm_energy(float(m.group(6)), m.group(7))
            if op1 in {">", ">=", "<", "<="} and op2 in {">", ">=", "<", "<="}:
                clauses.append((
                    "cutoff",
                    f"p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {op1} ? AND CAST(p.value AS REAL) {op2} ?",
                    [u1, v1, v2],
                ))
                parsed_ops.append({"field": "cutoff", "op": "range_and", "bounds": [[op1, v1], [op2, v2]], "unit": u1})
            else:
                clauses.append((
                    "cutoff",
                    f"p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {op1} ?",
                    [u1, v1],
                ))
                parsed_ops.append({"field": "cutoff", "op": op1, "value": v1, "unit": u1})
                clauses.append((
                    "cutoff",
                    f"p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {op2} ?",
                    [u1, v2],
                ))
                parsed_ops.append({"field": "cutoff", "op": op2, "value": v2, "unit": u1})
            target_fields.append("cutoff")
            mark(m)

        # 4d) Shared-unit cutoff OR list (e.g. "400 或 500 eV")
        for m in re.finditer(
            r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*(?:或者|或|\bor\b)\s*(\d+(?:\.\d+)?)\s*(keV|eV|Ry|Ha)(?![A-Za-z0-9])",
            ql,
            re.I,
        ):
            if overlaps(m):
                continue
            v1, u1 = norm_energy(float(m.group(1)), m.group(3))
            v2, _ = norm_energy(float(m.group(2)), m.group(3))
            clauses.append(("cutoff", "p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) IN (?, ?)", [u1, v1, v2]))
            target_fields.append("cutoff")
            parsed_ops.append({"field": "cutoff", "op": "in", "value": [v1, v2], "unit": u1})
            mark(m)

        # 5) Cutoff energy with prefix OR postfix comparator (supports keV, ≥, ≤, 以上/以下)
        for m in re.finditer(
            rf"{cmp_pat}\s*(\d+(?:\.\d+)?)\s*(keV|eV|Ry|Ha)(?![A-Za-z0-9])\s*(及以上|以上|及以下|以下)?",
            ql,
            re.I,
        ):
            if overlaps(m):
                continue
            left_ctx = ql[max(0, m.start() - 16) : m.start()]
            if non_cutoff_ctx.search(left_ctx):
                continue
            if m.group(1) and m.group(4):
                continue
            op = norm_op(m.group(4) or m.group(1))
            num, canon_u = norm_energy(float(m.group(2)), m.group(3))
            clauses.append((
                "cutoff",
                f"p.field='cutoff' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {op} ?",
                [canon_u, num],
            ))
            target_fields.append("cutoff")
            parsed_ops.append({"field": "cutoff", "op": op, "value": num, "unit": canon_u})
            mark(m)

        # 6) Water molecule count (prefix OR reverse form: "至少 32 个水分子", "32 个水分子以上", "水分子数为 32")
        for m in re.finditer(rf"{cmp_pat}\s*(\d{{1,3}})\s*个?\s*(及以上|以上|及以下|以下)?\s*(?:显式)?(?:水分子|water\s+molecules?|H2O\s+molecules?)\s*(及以上|以上|及以下|以下)?", ql, re.I):
            if overlaps(m):
                continue
            if sum(bool(g) for g in (m.group(1), m.group(3), m.group(4))) >= 2:
                continue
            op = norm_op(m.group(4) or m.group(3) or m.group(1))
            num = float(m.group(2))
            clauses.append((
                "water_molecule_count",
                f"p.field='water_molecule_count' AND CAST(p.value AS REAL) {op} ?",
                [num],
            ))
            target_fields.append("water_molecule_count")
            parsed_ops.append({"field": "water_molecule_count", "op": op, "value": num, "unit": "molecules"})
            mark(m)
        for m in re.finditer(rf"(?:显式)?(?:水分子|water\s+molecules?)(?:数量|数)?\s*{cmp_pat}\s*(\d{{1,3}})\s*个?\s*(及以上|以上|及以下|以下)?", ql, re.I):
            if overlaps(m):
                continue
            if m.group(1) and m.group(3):
                continue
            op = norm_op(m.group(3) or m.group(1))
            num = float(m.group(2))
            clauses.append((
                "water_molecule_count",
                f"p.field='water_molecule_count' AND CAST(p.value AS REAL) {op} ?",
                [num],
            ))
            target_fields.append("water_molecule_count")
            parsed_ops.append({"field": "water_molecule_count", "op": op, "value": num, "unit": "molecules"})
            mark(m)

        # 7) Water layer count (e.g. 三层水, 三层显式水, 2 双层水, 3 water layers)
        for m in re.finditer(rf"{cmp_pat}\s*(\d+(?:\.\d+)?|一|二|两|三|四|五|六)\s*(双)?层\s*(?:显式)?水", ql):
            if overlaps(m):
                continue
            op = norm_op(m.group(1))
            val = float(zh_nums.get(m.group(2), m.group(2)))
            unit = "bilayers" if m.group(3) else "layers"
            clauses.append((
                "water_layer_count",
                f"p.field='water_layer_count' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {op} ?",
                [unit, val],
            ))
            target_fields.append("water_layer_count")
            parsed_ops.append({"field": "water_layer_count", "op": op, "value": val, "unit": unit})
            mark(m)
        for m in re.finditer(rf"{cmp_pat}\s*(\d+|one|two|three|four|five|six)\s+(?:explicit\s+)?(?:water|H2O)\s+(bi)?layers?\b", ql, re.I):
            if overlaps(m):
                continue
            op = norm_op(m.group(1))
            raw_v = m.group(2).lower()
            val = float(zh_nums.get(raw_v, raw_v))
            unit = "bilayers" if m.group(3) else "layers"
            clauses.append((
                "water_layer_count",
                f"p.field='water_layer_count' AND LOWER(p.unit)=LOWER(?) AND CAST(p.value AS REAL) {op} ?",
                [unit, val],
            ))
            target_fields.append("water_layer_count")
            parsed_ops.append({"field": "water_layer_count", "op": op, "value": val, "unit": unit})
            mark(m)

        # 8) Vacuum layer with Å <-> nm unit unification and prefix/postfix comparators
        vac_sql_expr = "ROUND(CAST(p.value AS REAL) * (CASE WHEN LOWER(p.unit)='nm' THEN 10.0 ELSE 1.0 END), 6)"
        vac_unit_guard = "p.unit IN ('Å','å','nm','NM','angstrom','Angstrom')"
        for m in re.finditer(rf"{cmp_pat}\s*(\d+(?:\.\d+)?)\s*(Å|angstrom|nm)\s*(及以上|以上|及以下|以下)?\s*(?:的)?(?:真空层|vacuum(?:\s+layer)?)\s*(及以上|以上|及以下|以下)?", ql, re.I):
            if overlaps(m):
                continue
            if sum(bool(g) for g in (m.group(1), m.group(4), m.group(5))) >= 2:
                continue
            op = norm_op(m.group(5) or m.group(4) or m.group(1))
            val = float(m.group(2))
            unit = "nm" if m.group(3).lower() == "nm" else "Å"
            val_a = round(val * 10.0, 6) if unit == "nm" else round(val, 6)
            clauses.append((
                "vacuum_layer",
                f"p.field='vacuum_layer' AND {vac_unit_guard} AND {vac_sql_expr} {op} ?",
                [val_a],
            ))
            target_fields.append("vacuum_layer")
            parsed_ops.append({"field": "vacuum_layer", "op": op, "value": val_a, "unit": "Å", "original_value": val, "original_unit": unit})
            mark(m)
        for m in re.finditer(rf"(?:真空层|vacuum(?:\s+layer)?)\s*{cmp_pat}\s*(\d+(?:\.\d+)?)\s*(Å|angstrom|nm)\s*(及以上|以上|及以下|以下)?", ql, re.I):
            if overlaps(m):
                continue
            if m.group(1) and m.group(4):
                continue
            op = norm_op(m.group(4) or m.group(1))
            val = float(m.group(2))
            unit = "nm" if m.group(3).lower() == "nm" else "Å"
            val_a = round(val * 10.0, 6) if unit == "nm" else round(val, 6)
            clauses.append((
                "vacuum_layer",
                f"p.field='vacuum_layer' AND {vac_unit_guard} AND {vac_sql_expr} {op} ?",
                [val_a],
            ))
            target_fields.append("vacuum_layer")
            parsed_ops.append({"field": "vacuum_layer", "op": op, "value": val_a, "unit": "Å", "original_value": val, "original_unit": unit})
            mark(m)

        # 9a) Potential RANGE on a single row (e.g. "-0.8 到 -0.5 V vs RHE")
        for m in re.finditer(
            r"([−\-+]?\d+(?:\.\d+)?)\s*(?:(mV|V)\s*)?(?:到|至|~|～|–|—|\bto\b)\s*([−\-+]?\d+(?:\.\d+)?)\s*(mV|V)\s*(?:vs\.?|versus|相对于?)?\s*(Ag/AgCl|Fc\+/Fc|RHE|SHE|NHE|SCE|PZC)(?![A-Za-z0-9])",
            ql,
            re.I,
        ):
            if overlaps(m):
                continue
            lo_u = m.group(2) or m.group(4)
            v1 = norm_volt(float(m.group(1).replace("−", "-")), lo_u)
            v2 = norm_volt(float(m.group(3).replace("−", "-")), m.group(4))
            lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
            ref_e = m.group(5)
            clauses.append((
                "potential_V",
                "p.field='potential_V' AND CAST(p.value AS REAL) >= ? AND CAST(p.value AS REAL) <= ? AND LOWER(p.ref_electrode)=LOWER(?)",
                [lo, hi, ref_e],
            ))
            target_fields.append("potential_V")
            parsed_ops.append({"field": "potential_V", "op": "between", "value": [lo, hi], "unit": "V", "ref_electrode": ref_e})
            mark(m)

        # 9) Potential with numeric value (V or mV) + ref electrode + prefix/postfix comparator
        for m in re.finditer(
            rf"{cmp_pat}\s*([−\-+]?\d+(?:\.\d+)?)\s*(mV|V)\s*(?:vs\.?|versus|相对于?)?\s*(Ag/AgCl|Fc\+/Fc|RHE|SHE|NHE|SCE|PZC)(?![A-Za-z0-9])\s*(及以上|以上|及以下|以下)?",
            ql,
            re.I,
        ):
            if overlaps(m):
                continue
            if m.group(1) and m.group(5):
                continue
            op = norm_op(m.group(5) or m.group(1))
            val = norm_volt(float(m.group(2).replace("−", "-")), m.group(3))
            ref_e = m.group(4)
            clauses.append((
                "potential_V",
                f"p.field='potential_V' AND CAST(p.value AS REAL) {op} ? AND LOWER(p.ref_electrode)=LOWER(?)",
                [val, ref_e],
            ))
            target_fields.append("potential_V")
            parsed_ops.append({"field": "potential_V", "op": op, "value": val, "unit": "V", "ref_electrode": ref_e})
            mark(m)

        # 10) Functionals (allow MULTIPLE functionals, e.g. "PBE 或 RPBE", "PBE 和 RPBE"!)
        for func in _KNOWN_PARAM_FUNCTIONALS:
            for m in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(func)}(?![A-Za-z0-9])", ql, re.I):
                if overlaps(m):
                    continue
                if func == "SCAN" and "SCAN" not in ql[m.start() : m.end()]:
                    continue
                clauses.append(("functional", "p.field='functional' AND LOWER(p.value)=LOWER(?)", [func]))
                target_fields.append("functional")
                parsed_ops.append({"field": "functional", "op": "=", "value": func})
                mark(m)

        # 11) Solvation models
        for solv in _KNOWN_PARAM_SOLVATION:
            m = re.search(rf"(?<![A-Za-z0-9]){re.escape(solv)}(?![A-Za-z0-9])", ql, re.I)
            if m and not overlaps(m):
                if solv == "VASPsol++":
                    clauses.append(("solvation_model", "p.field='solvation_model' AND LOWER(p.value)='vaspsol++'", []))
                elif solv == "VASPsol":
                    clauses.append(("solvation_model", "p.field='solvation_model' AND LOWER(p.value)='vaspsol'", []))
                else:
                    clauses.append(("solvation_model", "p.field='solvation_model' AND LOWER(p.value) LIKE LOWER(?)", [f"%{solv}%"]))
                target_fields.append("solvation_model")
                parsed_ops.append({"field": "solvation_model", "op": "=", "value": solv})
                mark(m)
                break

        # 12) Software
        for sw in _KNOWN_PARAM_SOFTWARE:
            m = re.search(rf"(?<![A-Za-z0-9]){re.escape(sw)}(?![A-Za-z0-9])", ql, re.I)
            if m and not overlaps(m):
                clauses.append(("software", "p.field='software' AND LOWER(p.value) LIKE LOWER(?)", [f"%{sw}%"]))
                target_fields.append("software")
                parsed_ops.append({"field": "software", "op": "=", "value": sw})
                mark(m)
                break

        # 13) Dispersion
        for disp in _KNOWN_PARAM_DISPERSION:
            m = re.search(rf"(?<![A-Za-z0-9]){re.escape(disp)}(?![A-Za-z0-9])", ql, re.I)
            if m and not overlaps(m):
                clauses.append(("dispersion", "p.field='dispersion' AND LOWER(p.value) LIKE LOWER(?)", [f"%{disp}%"]))
                target_fields.append("dispersion")
                parsed_ops.append({"field": "dispersion", "op": "=", "value": disp})
                mark(m)
                break

        # 14) Reference electrode alone
        for ref in _KNOWN_PARAM_REFS:
            m = re.search(rf"(?<![A-Za-z0-9]){re.escape(ref)}(?![A-Za-z0-9])", ql, re.I)
            if m and not overlaps(m):
                clauses.append(("potential_V", "p.field='potential_V' AND LOWER(p.ref_electrode)=LOWER(?)", [ref]))
                target_fields.append("potential_V")
                parsed_ops.append({"field": "potential_V", "op": "ref=", "value": ref})
                mark(m)
                break

        # 15) Field-only hints when no specific value clause matched
        if not clauses:
            field_groups = [
                (("截断能", "cutoff", "encut"), ["cutoff"]),
                (("k点", "k-point", "kmesh"), ["kpoints"]),
                (("水分子",), ["water_molecule_count"]),
                (("水层数", "几层水", "双层水"), ["water_layer_count"]),
                (("水层厚度", "水厚"), ["water_thickness_A"]),
                (("配位数", "水合壳", "溶剂化壳"), ["solvation_coordination"]),
                (("真空层",), ["vacuum_layer"]),
                (("泛函",), ["functional"]),
                (("色散",), ["dispersion"]),
                (("电位", "电势"), ["potential_V"]),
                (("溶剂模型", "溶剂"), ["solvation_model"]),
                (("软件",), ["software"]),
            ]
            ql_low = ql.lower()
            for kws, flds in field_groups:
                hit_kw = next((kw for kw in kws if kw in ql_low), None)
                if hit_kw:
                    m_kw = re.search(re.escape(hit_kw), ql, re.I)
                    if m_kw and not overlaps(m_kw):
                        ph = ",".join("?" for _ in flds)
                        clauses.append((flds[0], f"p.field IN ({ph})", list(flds)))
                        target_fields.extend(flds)
                        parsed_ops.append({"fields": flds, "op": "exists"})
                        mark(m_kw)
                        break

        # 16) Build residual BEFORE removing logical connectors so OR/AND logic is preserved
        chars = list(ql)
        for s, e in consumed_spans:
            for idx in range(max(0, s), min(len(chars), e)):
                chars[idx] = " "
        raw_residual = "".join(chars)

        has_or = bool(re.search(r"或者|或|(?<![A-Za-z])or(?![A-Za-z])", raw_residual, re.I))
        has_and = bool(re.search(r"且|并且|而且|同时|以及|和|与|&|(?<![A-Za-z])and(?![A-Za-z])", raw_residual, re.I))
        if has_or and has_and and len(clauses) >= 2:
            unsupported.append("混合逻辑（同时含“或”和“且/和/&”）")
        logic = "or" if (has_or and not has_and and len(clauses) >= 2) else "and"

        residual = raw_residual
        # Strip ONLY unambiguous structural boilerplate (NOT single-char metals like 铜/银/金!)
        _BOILERPLATE = (
            "哪些文献", "哪些论文", "哪些文章", "多少篇", "列出所有", "列出全部",
            "统计一下", "全部列出", "统计", "筛选", "色散修正", "计算", "使用过",
            "使用了", "使用", "采用了", "采用", "用了", "含有", "包含", "带有",
            "同时", "同篇", "以及", "或者", "而且", "并且", "介于", "进行", "研究",
            "论文", "文献", "文章", "截断能", "泛函", "色散", "溶剂模型", "溶剂",
            "软件", "参数", "条件", "下计算", "电位", "电势", "什么", "哪些",
            "如何", "怎么", "一下", "所有", "全部",
            "的", "在", "下", "中", "上", "里", "和", "与", "及", "或", "且",
            "都", "了", "吗", "呢", "个", "是", "为", "有", "对", "按", "查",
            "用", "含", "带", "&",
        )
        for bp in _BOILERPLATE:
            residual = residual.replace(bp, " ")
        # NEVER strip unconsumed math operators (< > = ! ≠ ≤ ≥ ≈ / ~) so they trigger unsupported_conditions!
        residual = re.sub(r"[，。？！、；：“”‘’（）()【】\[\]{},.?;:'\"\\|—–_+*#]+", " ", residual)

        for m in re.finditer(r"[<>=!≠≤≥≈/~]+", residual):
            unsupported.append(m.group(0))

        for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9_+\-]*", residual):
            tok = m.group(0)
            if tok.lower() in _KNOWN_ASCII_NOISE:
                continue
            unsupported.append(tok)
        # Flag ANY leftover Chinese sequence (length >= 1 catches single-char metals like 铜/银!)
        for m in re.finditer(r"[\u4e00-\u9fff]+", residual):
            unsupported.append(m.group(0))

        if ql and not clauses and not doc_clauses and not unsupported:
            unsupported.append(ql)

        return (
            clauses,
            doc_clauses,
            list(dict.fromkeys(target_fields)),
            parsed_ops,
            logic,
            list(dict.fromkeys(unsupported)),
        )

    def query_params(
        self,
        fields: list[str] | None = None,
        filters: dict[str, Any] | None = None,
        query_text: str | None = None,
        *,
        include_si: bool = True,
        include_preprints: bool = True,
        only_computational: bool = False,
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        filters = dict(filters or {})
        limit = max(1, min(int(limit or 60), 200))
        offset = max(0, int(offset or 0))
        dcols = self._doc_columns_present()

        applied_filters: dict[str, Any] = {
            "doc_type": filters.get("doc_type", "paper"),
            "include_si": bool(include_si),
            "include_preprints": bool(include_preprints),
            "only_computational": bool(only_computational),
        }

        if not include_si and filters.get("is_si") is True:
            applied_filters["is_si"] = True
            return {
                "status": "filter_conflict",
                "rows": [],
                "count": 0,
                "applied_filters": applied_filters,
                "unsupported_conditions": [],
                "coverage": {
                    "scope_papers": 0, "scope_dft_papers": 0, "scope_papers_with_si": 0,
                    "target_fields": list(fields or []),
                    "papers_with_target_field": 0, "papers_with_all_target_fields": 0,
                    "papers_without_target_field": 0,
                    "matched_rows_total": 0, "matched_unique_papers": 0,
                    "returned_rows": 0, "offset": offset, "truncated": False,
                    "verified_matched_papers": 0,
                    "counting_unit": "canonical_document",
                    "statistical_basis": "machine_extracted_candidates",
                    "publisher_si_gaps": [],
                },
                "warnings": ["参数冲突：include_si=false 与 filters.is_si=true 不可同时满足，已返回空结果。"],
                "note": "include_si=false 与 filters.is_si=true 冲突，请只保留其中一项。",
            }

        if filters.get("doc_type") and str(filters["doc_type"]) != "paper":
            return {
                "status": "no_matches",
                "rows": [],
                "count": 0,
                "applied_filters": applied_filters,
                "unsupported_conditions": [],
                "coverage": {
                    "scope_papers": 0, "scope_dft_papers": 0, "scope_papers_with_si": 0,
                    "target_fields": list(fields or []),
                    "papers_with_target_field": 0, "papers_with_all_target_fields": 0,
                    "papers_without_target_field": 0,
                    "matched_rows_total": 0, "matched_unique_papers": 0,
                    "returned_rows": 0, "offset": offset, "truncated": False,
                    "verified_matched_papers": 0,
                    "counting_unit": "canonical_document",
                    "statistical_basis": "machine_extracted_candidates",
                    "publisher_si_gaps": [],
                },
                "warnings": ["参数表仅收录论文（paper），不涵盖手册或教程。"],
                "note": "指定资料类型不含结构化参数候选，请改用 search_kb 检索手册/教程正文。",
            }

        # Parse query_text FIRST so doc-level constraints (e.g. year < 2020) enter scope_where
        parsed_clauses: list[tuple[str, str, list[Any]]] = []
        parsed_doc_clauses: list[tuple[str, list[Any]]] = []
        parsed_fields: list[str] = []
        parsed_ops: list[dict[str, Any]] = []
        logic = "and"
        unsupported: list[str] = []
        if query_text and query_text.strip():
            parsed_clauses, parsed_doc_clauses, parsed_fields, parsed_ops, logic, unsupported = self._parse_param_query(query_text)
            if parsed_ops:
                applied_filters["parsed_conditions"] = parsed_ops
                applied_filters["logic"] = logic

        # Scope WHERE on docs d (used for coverage denominators!)
        scope_where = ["d.is_canonical = 1", "d.doc_type = 'paper'"]
        scope_args: list[Any] = []
        if not include_preprints:
            scope_where.append("COALESCE(d.is_preprint, 0) = 0")
        if only_computational:
            scope_where.append("COALESCE(d.has_dft, 0) = 1")
        if "year" in filters and filters["year"] is not None:
            scope_where.append("d.year = ?")
            scope_args.append(int(filters["year"]))
            applied_filters["year"] = int(filters["year"])
        if "doi" in filters and filters["doi"]:
            nd = _norm_doi(str(filters["doi"]))
            scope_where.append("LOWER(d.doi) = LOWER(?)")
            scope_args.append(nd)
            applied_filters["doi"] = nd
        if "doc_id" in filters and filters["doc_id"]:
            scope_where.append("LOWER(d.id) = LOWER(?)")
            scope_args.append(str(filters["doc_id"]))
            applied_filters["doc_id"] = str(filters["doc_id"])
        for dc_sql, dc_args in parsed_doc_clauses:
            scope_where.append(f"({dc_sql})")
            scope_args.extend(dc_args)

        scope_sql = " AND ".join(scope_where)
        scope_stats = self.con.execute(
            f"SELECT COUNT(*) AS n, SUM(COALESCE(d.has_dft,0)) AS dft, SUM(COALESCE(d.has_si,0)) AS si "
            f"FROM docs d WHERE {scope_sql}",
            scope_args,
        ).fetchone()
        scope_papers = int(scope_stats["n"] or 0)
        scope_dft_papers = int(scope_stats["dft"] or 0)
        scope_papers_with_si = int(scope_stats["si"] or 0)
        publisher_si_gaps = self._compute_publisher_si_gaps(scope_where, scope_args)

        # Param-level WHERE conditions
        p_where = list(scope_where)
        p_args: list[Any] = list(scope_args)
        if not include_si:
            p_where.append("p.is_si = 0")
        if "is_si" in filters:
            p_where.append("p.is_si = ?")
            p_args.append(int(bool(filters["is_si"])))
            applied_filters["is_si"] = bool(filters["is_si"])
        if "verified" in filters:
            p_where.append("p.verified = ?")
            p_args.append(int(bool(filters["verified"])))
            applied_filters["verified"] = bool(filters["verified"])
        if "ref_electrode" in filters and filters["ref_electrode"]:
            p_where.append("LOWER(p.ref_electrode) = LOWER(?)")
            p_args.append(str(filters["ref_electrode"]))
            applied_filters["ref_electrode"] = str(filters["ref_electrode"])
        if "field" in filters and filters["field"]:
            p_where.append("LOWER(p.field) = LOWER(?)")
            p_args.append(str(filters["field"]))
            applied_filters["field"] = str(filters["field"])
        if "value" in filters and filters["value"]:
            # Exact case-insensitive match by default (prevents PBE matching RPBE/PBE0)
            p_where.append("LOWER(p.value) = LOWER(?)")
            p_args.append(str(filters["value"]))
            applied_filters["value"] = str(filters["value"])
        if "value_contains" in filters and filters["value_contains"]:
            p_where.append("LOWER(p.value) LIKE LOWER(?)")
            p_args.append(f"%{filters['value_contains']}%")
            applied_filters["value_contains"] = str(filters["value_contains"])

        explicit_fields = list(fields or [])
        if explicit_fields:
            p_where.append(f"p.field IN ({','.join('?' for _ in explicit_fields)})")
            p_args.extend(explicit_fields)
            applied_filters["fields"] = explicit_fields

        target_fields = list(dict.fromkeys(explicit_fields + parsed_fields))
        if not target_fields and filters.get("field"):
            target_fields = [str(filters["field"])]

        # Compute papers_with_target_field (ANY) & papers_with_all_target_fields (ALL) BEFORE value filtering
        cov_where = list(scope_where)
        cov_args: list[Any] = list(scope_args)
        if not include_si:
            cov_where.append("p.is_si = 0")
        if "is_si" in filters:
            cov_where.append("p.is_si = ?")
            cov_args.append(int(bool(filters["is_si"])))
        if target_fields:
            cov_where.append(f"p.field IN ({','.join('?' for _ in target_fields)})")
            cov_args.extend(target_fields)
        papers_with_target_field = int(
            self.con.execute(
                f"SELECT COUNT(DISTINCT p.doc_id) FROM params p JOIN docs d ON d.id = p.doc_id "
                f"WHERE {' AND '.join(cov_where)}",
                cov_args,
            ).fetchone()[0]
        )
        if len(target_fields) >= 2:
            papers_with_all_target_fields = int(
                self.con.execute(
                    f"SELECT COUNT(*) FROM ("
                    f"  SELECT p.doc_id FROM params p JOIN docs d ON d.id = p.doc_id "
                    f"  WHERE {' AND '.join(cov_where)} GROUP BY p.doc_id "
                    f"  HAVING COUNT(DISTINCT p.field) = ?"
                    f")",
                    [*cov_args, len(target_fields)],
                ).fetchone()[0]
            )
        else:
            papers_with_all_target_fields = papers_with_target_field

        base_coverage = {
            "scope_papers": scope_papers,
            "scope_dft_papers": scope_dft_papers,
            "scope_papers_with_si": scope_papers_with_si,
            "target_fields": target_fields,
            "papers_with_target_field": papers_with_target_field,
            "papers_with_all_target_fields": papers_with_all_target_fields,
            "papers_without_target_field": max(0, scope_papers - papers_with_target_field),
            "matched_rows_total": 0,
            "matched_unique_papers": 0,
            "returned_rows": 0,
            "offset": offset,
            "truncated": False,
            "verified_matched_papers": 0,
            "counting_unit": "canonical_document",
            "statistical_basis": "machine_extracted_candidates",
            "publisher_si_gaps": publisher_si_gaps,
        }

        if unsupported:
            return {
                "status": "unsupported_conditions",
                "rows": [],
                "count": 0,
                "applied_filters": applied_filters,
                "unsupported_conditions": unsupported,
                "coverage": base_coverage,
                "warnings": [
                    f"以下条件无法在结构化参数表中精确筛选：{', '.join(unsupported)}；未返回伪匹配结果。"
                ],
                "note": "参数表不支持晶面/材料/未识别限定词；可改用 search_kb 做全文与 SI 检索。",
            }

        # Combine parsed clauses honoring OR vs same-row AND vs cross-field doc INTERSECT
        warnings: list[str] = [
            "参数均为机器抽取候选（verified=0），必须结合 quote 与原文核对是否为本文最终设置。",
        ]
        if parsed_clauses:
            applied_filters["query_text"] = query_text.strip()
            if logic == "or":
                or_clause = " OR ".join(f"({c_sql})" for _, c_sql, _ in parsed_clauses)
                p_where.append(f"({or_clause})")
                for _, _, c_args in parsed_clauses:
                    p_args.extend(c_args)
            else:
                # Merge multiple AND range bounds (>, >=, <, <=) on the SAME field onto a SINGLE param row,
                # while keeping distinct equality conditions (e.g. PBE AND RPBE) as separate doc_id INTERSECT!
                range_ops = {">", ">=", "<", "<=", "between", "chain", "range_and"}
                by_field_range: dict[str, list[tuple[str, list[Any]]]] = {}
                merged_groups: list[tuple[str, list[Any]]] = []
                for idx_c, (fg, c_sql, c_args) in enumerate(parsed_clauses):
                    op_kind = (
                        parsed_ops[idx_c + len(parsed_doc_clauses)].get("op")
                        if (idx_c + len(parsed_doc_clauses)) < len(parsed_ops)
                        else "="
                    )
                    if op_kind in range_ops:
                        by_field_range.setdefault(fg, []).append((c_sql, c_args))
                    else:
                        merged_groups.append((c_sql, c_args))
                for fg, items in by_field_range.items():
                    if len(items) == 1:
                        merged_groups.append(items[0])
                    else:
                        comb_sql = " AND ".join(f"({s})" for s, _ in items)
                        comb_args: list[Any] = []
                        for _, a in items:
                            comb_args.extend(a)
                        merged_groups.append((comb_sql, comb_args))

                if len(merged_groups) >= 2:
                    intersect_parts = []
                    intersect_args: list[Any] = []
                    si_sub = " AND p2.is_si = 0" if not include_si else ""
                    if "is_si" in filters:
                        si_sub += f" AND p2.is_si = {int(bool(filters['is_si']))}"
                    for c_sql, c_args in merged_groups:
                        c_sql2 = c_sql.replace("p.", "p2.")
                        intersect_parts.append(f"SELECT p2.doc_id FROM params p2 WHERE ({c_sql2}){si_sub}")
                        intersect_args.extend(c_args)
                    p_where.append("p.doc_id IN (" + " INTERSECT ".join(intersect_parts) + ")")
                    p_args.extend(intersect_args)
                    or_clause = " OR ".join(f"({c_sql})" for c_sql, _ in merged_groups)
                    p_where.append(f"({or_clause})")
                    for _, c_args in merged_groups:
                        p_args.extend(c_args)
                    warnings.append("多条件按同篇论文交集筛选；同篇同时出现不代表属于同一算例，请回查原文确认。")
                else:
                    c_sql, c_args = merged_groups[0]
                    p_where.append(f"({c_sql})")
                    p_args.extend(c_args)

        if publisher_si_gaps:
            gap_str = ", ".join(f"{g['prefix']} ({g['papers_with_si']}/{g['total_papers']})" for g in publisher_si_gaps[:4])
            warnings.append(f"来源覆盖偏差提醒：以下主要出版社在本库均无附挂 SI：{gap_str}。统计仅反映本地可见样本，不能外推为全领域比例。")

        where_sql = " AND ".join(p_where)
        totals = self.con.execute(
            f"""
            SELECT COUNT(*) AS n_rows,
                   COUNT(DISTINCT p.doc_id) AS n_docs,
                   COUNT(DISTINCT CASE WHEN p.verified=1 THEN p.doc_id END) AS n_ver
            FROM params p JOIN docs d ON d.id = p.doc_id
            WHERE {where_sql}
            """,
            p_args,
        ).fetchone()
        matched_rows_total = int(totals["n_rows"] or 0)
        matched_unique_papers = int(totals["n_docs"] or 0)
        verified_matched_papers = int(totals["n_ver"] or 0)

        opt_doc = []
        for col, default in (
            ("local_file_version", "'unverified'"),
            ("file_doi_detected", "''"),
            ("doi_mismatch", "0"),
            ("si_meta_json", "'{}'"),
        ):
            opt_doc.append(f"d.{col}" if col in dcols else f"{default} AS {col}")

        rows_raw = self.con.execute(
            f"""
            SELECT p.*, d.title, d.doi, d.year, d.journal, d.is_preprint, d.path AS doc_path,
                   c.text_source, c.source_path AS chunk_source_path, c.section AS chunk_section,
                   {', '.join(opt_doc)}
            FROM params p
            JOIN docs d ON d.id = p.doc_id
            LEFT JOIN chunks c ON c.id = p.source_block_id
            WHERE {where_sql}
            ORDER BY p.is_si DESC, COALESCE(d.year, 0) DESC, p.doc_id, p.field
            LIMIT ? OFFSET ?
            """,
            [*p_args, limit, offset],
        ).fetchall()

        out_rows = []
        for r in rows_raw:
            d = dict(r)
            raw_doi = (d.get("doi") or "").strip()
            work_doi = raw_doi if raw_doi.startswith("10.") else None
            d["work_doi"] = work_doi
            d["work_id"] = raw_doi or d.get("doc_id")
            is_si_b = bool(d.get("is_si"))
            d["is_si"] = is_si_b
            d["is_preprint"] = bool(d.get("is_preprint"))
            doi_mm = bool(d.get("doi_mismatch"))
            d["doi_mismatch"] = doi_mm
            raw_sp = (d.pop("chunk_source_path", None) or "").replace("\\", "/")
            doc_path = d.pop("doc_path", None)
            eff_path = raw_sp or doc_path or ""
            d["resolved_path"] = self.resolve_doc_path(eff_path)
            d["path"] = d["resolved_path"]
            d["evidence_file"] = Path(eff_path).name if eff_path else ""
            d["evidence_role"] = "supporting_information" if is_si_b else "main_text"
            local_ver = d.get("local_file_version") or ("preprint" if d["is_preprint"] else "unverified")
            d["local_file_version"] = local_ver
            si_meta_raw = d.pop("si_meta_json", None)
            if is_si_b:
                sm = {}
                if si_meta_raw:
                    try:
                        sm = json.loads(si_meta_raw).get(raw_sp) or {}
                    except Exception:
                        sm = {}
                d["evidence_version"] = sm.get("evidence_version", "unverified")
                d["associated_doi"] = sm.get("associated_doi") or work_doi
                d["version_match"] = sm.get("version_match", "mismatch_risk" if local_ver == "preprint" else "unverified")
            else:
                d["evidence_version"] = local_ver
                d["associated_doi"] = d.get("file_doi_detected") or work_doi
                d["version_match"] = "mismatch" if doi_mm else ("matched" if local_ver == "publisher" else "unverified")
            vw_parts = []
            if doi_mm:
                vw_parts.append(f"本地正文检测 DOI ({d.get('file_doi_detected')}) 与登记 DOI ({work_doi or d['work_id']}) 不一致")
            if local_ver == "preprint":
                vw_parts.append("本地正文为预印本")
            elif local_ver == "accepted_manuscript":
                vw_parts.append("本地正文为同行评审接收稿")
            if is_si_b and d["version_match"] in {"mismatch_risk", "unverified"}:
                vw_parts.append("SI 与正文发表版本对应关系未人工核实")
            d["version_warning"] = "；".join(vw_parts) if vw_parts else ""
            d["locator"] = _build_locator(
                path_str=eff_path,
                text_source=d.pop("text_source", None),
                page=d.get("source_page"),
                section=d.pop("chunk_section", None),
            )
            out_rows.append(d)

        base_coverage.update({
            "matched_rows_total": matched_rows_total,
            "matched_unique_papers": matched_unique_papers,
            "returned_rows": len(out_rows),
            "truncated": (offset + len(out_rows)) < matched_rows_total,
            "verified_matched_papers": verified_matched_papers,
        })

        if matched_rows_total == 0:
            status = "no_matches"
            note = "当前筛选条件已成功执行，但在参数表中没有匹配记录（不代表领域内不存在该参数）。"
        elif not out_rows:
            status = "out_of_range"
            note = (
                f"当前分页 offset={offset} 超出结果末尾；实际共有 {matched_rows_total} 条候选、"
                f"{matched_unique_papers} 篇独立论文匹配。"
            )
        else:
            status = "ok"
            joint_info = (
                f"（同时具备全部 {len(target_fields)} 个目标字段的论文 {papers_with_all_target_fields} 篇）"
                if len(target_fields) >= 2
                else ""
            )
            note = (
                f"在当前筛选范围内 {scope_papers} 篇论文（含 SI {scope_papers_with_si} 篇）中，"
                f"目标字段有候选的论文为 {papers_with_target_field} 篇{joint_info}，"
                f"按库内规范文档去重命中 {matched_unique_papers} 篇 / {matched_rows_total} 条未核验候选（注：同一研究的双语/双版本 DOI 如 ange/anie 在库内计为不同规范文档）。"
            )
        return {
            "status": status,
            "rows": out_rows,
            "count": len(out_rows),
            "applied_filters": applied_filters,
            "unsupported_conditions": [],
            "coverage": base_coverage,
            "warnings": warnings,
            "note": note,
        }

    def log_query(
        self, query: str, mode: str, rewritten: str, filters: dict[str, Any], confidence: str,
        *, enable_log: bool = False,
    ) -> int:
        if self.readonly or not enable_log:
            return 0
        cur = self.con.execute(
            "INSERT INTO query_log (query,mode,rewritten,filters,confidence) VALUES (?,?,?,?,?)",
            (query, mode, rewritten, json.dumps(filters, ensure_ascii=False), confidence),
        )
        self.con.commit()
        return cur.lastrowid

    @staticmethod
    def content_hash(text: str | bytes) -> str:
        return hashlib.sha256(text if isinstance(text, bytes) else text.encode("utf-8")).hexdigest()
