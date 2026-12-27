from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..store.sqlite_store import Store, _norm_doi
from .query_opt import classify, rewrite
from .tokenizer import normalize_chem
from .vector_index import VectorIndex

_DEFAULT_CONFIG: dict[str, Any] = {
    "embed": {"model": "BAAI/bge-small-en-v1.5", "dim": 384},
    "rerank": {"model": "Xenova/ms-marco-MiniLM-L-6-v2", "lang": "en", "top_candidates": 20, "apply_sigmoid": True},
    "retrieval": {"bm25_top": 40, "vec_top": 40, "rrf_k": 60, "bm25_weight": 1.0, "vec_weight": 0.7, "max_per_doc": 3, "top_k": 8},
    "gate": {"rerank_high": 0.55, "rerank_low": 0.20, "bm25_fallback_high": 18.0, "bm25_fallback_low": 8.0},
}

_CONFIG_CACHE: dict[str, dict[str, Any]] = {}


def load_config(package_root: Path) -> dict[str, Any]:
    key = str(package_root.resolve())
    if key in _CONFIG_CACHE:
        return _CONFIG_CACHE[key]
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in _DEFAULT_CONFIG.items()}
    cfg_path = package_root / "config.yaml"
    if cfg_path.is_file():
        try:
            import yaml

            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            for section, val in loaded.items():
                if isinstance(val, dict) and isinstance(cfg.get(section), dict):
                    cfg[section].update(val)
                else:
                    cfg[section] = val
        except Exception:
            pass
    _CONFIG_CACHE[key] = cfg
    return cfg


_SOFTWARE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:VMD|MDAnalysis|VASPKIT|VASPsol\+\+|VASPsol|VTST|Materials\s*Studio|VESTA|Gaussian|VASP|"
    r"CP2K|GPAW|JDFTx|POTCAR|KPOINTS|INCAR|ENCUT|MDALGO|SMASS|TEBEG|POTIM|LVHAR|IDIPOL|LDIPOL|"
    r"NELECT|IMAGES|LCLIMB|LSOL|EB_K|LAMBDA_D_K|SIGMA|NSW|SPRING|d_a_cutoff|HydrogenBondAnalysis)(?![A-Za-z0-9])",
    re.I,
)
_HANDBOOK_INTENT_RE = re.compile(
    r"教程|手册|安装|使用步骤|操作步骤|怎么用|怎么使用|如何安装|如何操作|怎么设置|如何设置|参数含义|默认多少|默认值|"
    r"how\s+to|tutorial|manual|installation|user\s+guide|documentation",
    re.I,
)
_SCIENCE_TOPIC_RE = re.compile(
    r"CO2|CO₂|CO2RR|二氧化碳|一氧化碳|电催化|电极|电解液|催化剂|吸附|脱附|反应路径|过渡态|能垒|活化能|"
    r"过电位|恒电位|恒电势|巨正则|双电层|零电荷|界面水|显式水|氢键|阳离子|阴离子|偶联|二聚|溶剂化|"
    r"electrocat|adsor|desorp|reaction|barrier|overpotential|interface|double\s*layer|pzc|"
    r"cation|anion|dimer|coupling|solvation|(?<![A-Za-z0-9])(?:Au|Ag|Cu|Sn|Ni|Pt|Pd|Ir|Rh|Zn|Bi|In|Fe|Co)(?![A-Za-z0-9])",
    re.I,
)
_SPECIFIC_FACT_RE = re.compile(
    r"截断能|cutoff|cut-off|ENCUT|k点|k-point|k\s*网格|Monkhorst|真空层|vacuum|"
    r"水层|水分子|显式水|explicit\s+water|时间步长|POTIM|泛函|functional|色散|dispersion|"
    r"能垒|barrier|多少|多大|多厚|怎么选|默认值|default|参数|tag|LCLIMB|EB_K|LSOL|d_a_cutoff|distance\s+cutoff",
    re.I,
)
_DOI_IN_QUERY_RE = re.compile(
    r"(?<![A-Za-z0-9])(10\.\d{4,9}/(?:(?!;(?:https?://(?:dx\.)?doi\.org/|doi:|10\.\d{4,9}/))[A-Za-z0-9._;()/:+-])+)",
    re.I,
)
_ARXIV_IN_QUERY_RE = re.compile(r"(?<![A-Za-z0-9])(arxiv:\d{4}\.\d{4,5}(?:v\d+)?)(?![A-Za-z0-9])", re.I)

# Specific identifiers (hyphens like AB-1234, alphanumeric like Qzx9000, facets like Cu(111), fake all-caps tags)
_FACET_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Au|Ag|Cu|Sn|Ni|Pt|Pd|Ir|Rh|Zn|Bi|In|Fe|Co|Ru|Mo|W|Ti)\(\d{3,4}\)"
)
_HYPHEN_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2,8}-\d{2,6}(?![A-Za-z0-9])")
_ALNUM_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][a-z]{1,6}\d{3,6}(?![A-Za-z0-9])")
_ALLCAPS_TAG_RE = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Z]{7,}|[A-Z]{2,}_[A-Z0-9_]{2,})(?![A-Za-z0-9_])")
_TAG_CTX_RE = re.compile(r"(?i)\b(?:VASP|INCAR|VASPsol|VTST|tag|parameter)\b|标签|参数")

_SKIP_IDENTS = frozenset({
    "pbe-d3", "gc-dft", "ci-neb", "co-co", "d3-bj", "fe-n-c", "m06-2x",
    "kpoints", "potcar", "locpot", "outcar", "contcar", "poscar", "vaspkit",
    "mdanalysis", "vaspsol", "ibrion", "mdalgo", "icharg", "istart", "ismear",
    "ediffg", "lcharg", "lwave", "idipol", "ldipol", "nelect", "lclimb", "lreal",
    "lsol", "eb_k", "lambda_d_k", "d_a_cutoff", "h_a_cutoff", "isym", "ispin",
    "encut", "sigma", "smass", "tebeg", "potim", "lvhar", "images", "spring",
    "gaussian", "castep", "quantum", "espresso", "deepmd", "monkhorst",
    "electrocat", "supporting", "information", "methods", "abstract",
})


def _corpus_scope(
    query: str,
    query_en: str | None,
    filters: dict[str, Any],
    *,
    only_computational: bool = False,
) -> tuple[set[str] | None, bool]:
    """Return (doc_types, supplement_manuals). Uses BOTH query and query_en."""
    if filters.get("doc_type"):
        dt = str(filters["doc_type"])
        if only_computational and dt != "paper":
            return set(), False
        return {dt}, False
    if filters.get("doc_id"):
        if only_computational:
            return {"paper"}, False
        return None, False
    if only_computational:
        return {"paper"}, False

    combined = f"{query} {query_en or ''}"
    has_sw = bool(_SOFTWARE_RE.search(combined))
    has_hb = bool(_HANDBOOK_INTENT_RE.search(combined))
    has_sci = bool(_SCIENCE_TOPIC_RE.search(combined))
    if (has_hb or has_sw) and has_sci:
        return None, True
    if has_hb or has_sw:
        return {"manual", "tutorial"}, True
    if has_sci:
        return {"paper"}, False
    return None, False


def _identifiers_to_verify(query: str) -> list[str]:
    norm = normalize_chem(query)
    found: list[str] = []
    for pat in (_FACET_IDENT_RE, _HYPHEN_CODE_RE, _ALNUM_CODE_RE):
        for m in pat.finditer(norm):
            tok = m.group(0)
            if tok.lower() in _SKIP_IDENTS:
                continue
            found.append(tok)
    if _TAG_CTX_RE.search(norm):
        for m in _ALLCAPS_TAG_RE.finditer(norm):
            tok = m.group(0)
            if tok.lower() in _SKIP_IDENTS:
                continue
            found.append(tok)
    return list(dict.fromkeys(found))


def _row_passes_filters(
    row: dict[str, Any],
    filters: dict[str, Any],
    doc_types: set[str] | None,
    include_si: bool,
    include_preprints: bool,
    only_computational: bool,
) -> bool:
    if doc_types is not None and row.get("doc_type") not in doc_types:
        return False
    if not include_si and bool(row.get("is_si")):
        return False
    if "is_si" in filters and bool(row.get("is_si")) != bool(filters["is_si"]):
        return False
    if not include_preprints and bool(row.get("is_preprint")):
        return False
    if only_computational and (row.get("doc_type") != "paper" or not bool(row.get("has_dft"))):
        return False
    if filters.get("doc_id") and str(row.get("doc_id", "")).lower() != str(filters["doc_id"]).lower():
        return False
    if filters.get("doc_type") and str(row.get("doc_type", "")) != str(filters["doc_type"]):
        return False
    if "year" in filters and filters["year"] is not None:
        if row.get("year") is None or int(row["year"]) != int(filters["year"]):
            return False
    if filters.get("doi"):
        want = _norm_doi(str(filters["doi"])).lower()
        got = (row.get("doi") or "").lower()
        got_f = (row.get("file_doi_detected") or "").lower()
        if want not in {got, got_f}:
            return False
    return True


def _clean_extracted_id(raw: str) -> str:
    s = _norm_doi(raw)
    # Trim unbalanced trailing ')' (e.g. "(10.1039/d3sc06471a)")
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1]
    return s.rstrip(".,;:)]}>").strip()


def _extract_query_ids(query: str) -> list[str]:
    found: list[str] = []
    for m in _DOI_IN_QUERY_RE.finditer(query):
        found.append(_clean_extracted_id(m.group(1)))
    for m in _ARXIV_IN_QUERY_RE.finditer(query):
        found.append(m.group(1).strip())
    dedup: list[str] = []
    seen: set[str] = set()
    for item in found:
        if item and item.lower() not in seen:
            seen.add(item.lower())
            dedup.append(item)
    return dedup


def _extract_explicit_ids(query: str, filters: dict[str, Any]) -> list[str]:
    found: list[str] = []
    if filters.get("doi"):
        found.append(_clean_extracted_id(str(filters["doi"])))
    found.extend(_extract_query_ids(query))
    dedup: list[str] = []
    seen: set[str] = set()
    for item in found:
        if item and item.lower() not in seen:
            seen.add(item.lower())
            dedup.append(item)
    return dedup


def _resolve_single_id(store: Store, candidate: str) -> str | None:
    # Two-step priority: registered DOI first, file_doi_detected only as fallback!
    row = store.con.execute(
        "SELECT id FROM docs WHERE is_canonical=1 AND LOWER(doi)=LOWER(?) LIMIT 1",
        (candidate,),
    ).fetchone()
    if row:
        return str(row["id"])
    dcols = store._doc_columns_present()
    if "file_doi_detected" in dcols:
        row2 = store.con.execute(
            "SELECT id FROM docs WHERE is_canonical=1 AND file_doi_detected<>'' AND LOWER(file_doi_detected)=LOWER(?) LIMIT 1",
            (candidate,),
        ).fetchone()
        if row2:
            return str(row2["id"])
    return None


def _resolve_explicit_doc_id(store: Store, query: str, filters: dict[str, Any]) -> str | None:
    ids = _extract_explicit_ids(query, filters)
    for cand in ids:
        hit = _resolve_single_id(store, cand)
        if hit:
            return hit
    return None


def _format_evidence(row: dict[str, Any], score: float) -> dict[str, Any]:
    text = row.get("text") or ""
    if len(text) > 1500:
        text = text[:1500] + "…"
    return {
        "block_id": row["id"],
        "chunk_index": int(row.get("chunk_index") or 0),
        "text": text,
        "page": row.get("page"),
        "section": row.get("section") or "",
        "is_si": bool(row.get("is_si")),
        "doc_id": row.get("doc_id"),
        "work_id": row.get("work_id") or row.get("doi") or row.get("doc_id"),
        "work_doi": row.get("work_doi"),
        "title": row.get("title"),
        "doi": row.get("doi"),
        "score": round(float(score), 4),
        "source_type": row.get("doc_type"),
        "evidence_file": row.get("evidence_file") or "",
        "evidence_role": row.get("evidence_role") or ("supporting_information" if row.get("is_si") else "main_text"),
        "local_file_version": row.get("local_file_version") or "unverified",
        "file_doi_detected": row.get("file_doi_detected") or "",
        "doi_mismatch": bool(row.get("doi_mismatch")),
        "evidence_version": row.get("evidence_version") or "unverified",
        "associated_doi": row.get("associated_doi"),
        "version_match": row.get("version_match") or "unverified",
        "version_warning": row.get("version_warning") or "",
        "locator": row.get("locator"),
        "bbox": row.get("bbox"),
        "journal": row.get("journal"),
        "year": row.get("year"),
        "authors": row.get("authors"),
        "is_preprint": bool(row.get("is_preprint")),
        "has_dft": bool(row.get("has_dft")),
        "has_si": bool(row.get("has_si")),
        "path": row.get("path"),
        "parse_quality": row.get("parse_quality"),
        "text_source": row.get("text_source") or "pdf_text",
        "source_url": row.get("source_url"),
        "source_channel": row.get("source_channel"),
        "license": row.get("license"),
    }


def _apply_diversity(
    ranked_ids: list[tuple[str, float]],
    meta_map: dict[str, dict[str, Any]],
    max_per_doc: int,
    limit: int,
    *,
    allow_overflow: bool = True,
) -> list[str]:
    counts: dict[str, int] = {}
    chosen: list[str] = []
    overflow: list[str] = []
    for cid, _ in ranked_ids:
        row = meta_map.get(cid)
        if not row:
            continue
        did = row["doc_id"]
        if counts.get(did, 0) < max_per_doc:
            counts[did] = counts.get(did, 0) + 1
            chosen.append(cid)
            if len(chosen) >= limit:
                return chosen
        else:
            overflow.append(cid)
    if allow_overflow:
        for cid in overflow:
            if len(chosen) >= limit:
                break
            chosen.append(cid)
    return chosen


def search_kb(
    store: Store,
    query: str,
    mode: str = "auto",
    filters: dict[str, Any] | None = None,
    *,
    query_en: str | None = None,
    include_preprints: bool = True,
    only_computational: bool = False,
    include_si: bool = True,
    top_k: int | None = None,
) -> dict[str, Any]:
    filters = dict(filters or {})
    cfg = load_config(store.package_root)
    rcfg = cfg["retrieval"]
    gcfg = cfg["gate"]
    rrcfg = cfg["rerank"]
    k_final = max(1, min(int(top_k or rcfg["top_k"]), 20))

    if mode == "auto":
        mode = classify(query)

    # Do NOT enter stat mode when user explicitly restricts to manuals/tutorials
    if mode == "stat" and filters.get("doc_type") in {"manual", "tutorial"}:
        mode = "term"

    if not include_si and filters.get("is_si") is True:
        return {
            "mode": mode,
            "status": "filter_conflict",
            "confidence": "none",
            "confidence_note": "include_si=false 与 filters.is_si=true 相互冲突，未返回任何证据。",
            "backend": "filter_guard",
            "doi_status": [],
            "evidences": [],
            "warnings": ["参数冲突：include_si=false（排除补充材料）与 filters.is_si=true（仅看补充材料）不可同时满足，已返回空结果。"],
            "query_log_id": 0,
        }

    if mode == "stat":
        p_filters = {
            k: v for k, v in filters.items()
            if k in {"doc_id", "doc_type", "field", "verified", "is_si", "ref_electrode", "doi", "value", "year"}
        }
        p_res = store.query_params(
            fields=None,
            filters=p_filters or None,
            query_text=query,
            include_si=include_si,
            include_preprints=include_preprints,
            only_computational=only_computational,
            limit=(int(top_k) if top_k is not None else 60),
        )
        rows = p_res["rows"]
        conf = "low" if rows else "none"
        return {
            "mode": "stat",
            "status": p_res["status"],
            "confidence": conf,
            "confidence_note": "stat 模式返回的是结构化参数候选，confidence 仅表示是否有匹配候选，非人工核验结论。",
            "backend": "params_table",
            "evidences": rows,
            "coverage": p_res["coverage"],
            "applied_filters": p_res["applied_filters"],
            "unsupported_conditions": p_res["unsupported_conditions"],
            "note": p_res["note"],
            "warnings": p_res["warnings"],
            "query_log_id": 0,
        }

    # Explicit DOI / arXiv ID handling: strict filters.doc_id/filters.doi, missing-ID refusal, and honest multi-DOI comparison!
    filter_doi = _clean_extracted_id(str(filters["doi"])) if filters.get("doi") else ""
    query_ids = _extract_query_ids(query)
    if filters.get("doc_id"):
        filter_doc_id = str(filters["doc_id"]).strip()
        all_other_ids = _extract_explicit_ids(query, filters)
        if all_other_ids:
            dcols = store._doc_columns_present()
            fdoi_col = "file_doi_detected" if "file_doi_detected" in dcols else "'' AS file_doi_detected"
            doc_row = store.con.execute(
                f"SELECT id, doi, {fdoi_col} FROM docs WHERE LOWER(id)=LOWER(?) LIMIT 1",
                (filter_doc_id,),
            ).fetchone()
            aliases = set()
            if doc_row:
                for val in (doc_row["id"], doc_row["doi"], doc_row["file_doi_detected"]):
                    if val:
                        aliases.add(str(val).strip().lower())
            conflicting_ids = []
            for cand in all_other_ids:
                resolved = _resolve_single_id(store, cand)
                same_doc = bool(
                    doc_row
                    and (
                        (resolved and resolved.lower() == str(doc_row["id"]).lower())
                        or cand.lower() in aliases
                    )
                )
                if not same_doc:
                    conflicting_ids.append(cand)
            if conflicting_ids:
                return {
                    "mode": mode,
                    "status": "filter_conflict",
                    "confidence": "none",
                    "confidence_note": "结构化筛选 filters.doc_id 与其他指定的 DOI/标识冲突，未放宽过滤范围。",
                    "backend": "exact_id_filter",
                    "doi_status": [
                        {
                            "query_id": filter_doc_id,
                            "role": "filter_doc_id",
                            "found": bool(doc_row),
                            "doc_id": doc_row["id"] if doc_row else None,
                            "doi": doc_row["doi"] if doc_row else None,
                            "returned_evidences": 0,
                            "target_status": "filter_scope",
                        },
                        *[
                            {
                                "query_id": cid,
                                "role": "conflict_id",
                                "found": bool(_resolve_single_id(store, cid)),
                                "doc_id": _resolve_single_id(store, cid),
                                "returned_evidences": 0,
                                "target_status": "conflict_with_filter",
                            }
                            for cid in conflicting_ids
                        ],
                    ],
                    "evidences": [],
                    "warnings": [
                        f"filters.doc_id={filter_doc_id} 与指定的其他论文标识 {', '.join(conflicting_ids)} 冲突；严格执行结构化筛选，未返回范围外或错配论文。"
                    ],
                    "query_log_id": 0,
                }
    if filter_doi and not filters.get("doc_id"):
        conflicting = [qid for qid in query_ids if qid.lower() != filter_doi.lower()]
        if conflicting:
            return {
                "mode": mode,
                "status": "filter_conflict",
                "confidence": "none",
                "confidence_note": "结构化筛选 filters.doi 与问题正文中的其他 DOI 冲突，未放宽过滤范围。",
                "backend": "exact_id_filter",
                "doi_status": [
                    {"query_id": filter_doi, "role": "filter_doi", "found": bool(_resolve_single_id(store, filter_doi)), "returned_evidences": 0, "target_status": "filter_scope"},
                    *[
                        {"query_id": cid, "role": "query_doi", "found": bool(_resolve_single_id(store, cid)), "returned_evidences": 0, "target_status": "conflict_with_filter"}
                        for cid in conflicting
                    ],
                ],
                "evidences": [],
                "warnings": [
                    f"filters.doi={filter_doi} 与问题中指定的其他论文 {', '.join(conflicting)} 冲突；严格执行结构化筛选，未返回范围外论文。"
                ],
                "query_log_id": 0,
            }

    explicit_ids = ([filter_doi] if filter_doi else query_ids) if not filters.get("doc_id") else []
    explicit_doc_id: str | None = None
    doi_status: list[dict[str, Any]] = []
    if explicit_ids:
        dcols = store._doc_columns_present()
        lfv_col = "local_file_version" if "local_file_version" in dcols else "'unverified' AS local_file_version"
        matched_docs: list[dict[str, Any]] = []
        excluded_docs: list[dict[str, Any]] = []
        seen_dids: set[str] = set()
        for qid in explicit_ids:
            did = _resolve_single_id(store, qid)
            if not did:
                doi_status.append({
                    "query_id": qid,
                    "found": False,
                    "doc_id": None,
                    "doi": None,
                    "excluded_reasons": [],
                    "returned_evidences": 0,
                    "target_status": "not_found",
                })
                continue
            doc_row = store.con.execute(
                f"SELECT id, title, doc_type, is_preprint, has_dft, year, doi, {lfv_col} FROM docs WHERE id=?",
                (did,),
            ).fetchone()
            reasons: list[str] = []
            if not include_preprints and bool(doc_row["is_preprint"]):
                reasons.append("include_preprints=false（本地正文为预印本）")
            if only_computational and (doc_row["doc_type"] != "paper" or not bool(doc_row["has_dft"])):
                reasons.append("only_computational=true（目标非含 DFT/AIMD 计算的论文）")
            if filters.get("doc_type") and str(filters["doc_type"]) != str(doc_row["doc_type"]):
                reasons.append(f"doc_type={filters['doc_type']}（目标类型为 {doc_row['doc_type']}）")
            if "year" in filters and (doc_row["year"] is None or int(doc_row["year"]) != int(filters["year"])):
                reasons.append(f"year={filters['year']}（目标年份为 {doc_row['year']}）")
            entry = {
                "query_id": qid,
                "found": True,
                "doc_id": doc_row["id"],
                "doi": doc_row["doi"],
                "title": doc_row["title"],
                "local_file_version": doc_row["local_file_version"],
                "is_preprint": bool(doc_row["is_preprint"]),
                "excluded_reasons": reasons,
                "returned_evidences": 0,
                "target_status": "excluded_by_filters" if reasons else "pending",
            }
            doi_status.append(entry)
            if did not in seen_dids:
                seen_dids.add(did)
                if reasons:
                    excluded_docs.append(entry)
                else:
                    matched_docs.append(entry)

        # Case A: Explicitly named DOI(s) not in KB -> NEVER substitute other papers!
        if not matched_docs and not excluded_docs:
            missing_str = ", ".join(explicit_ids)
            return {
                "mode": mode,
                "status": "target_not_found",
                "confidence": "none",
                "confidence_note": "指定的 DOI/标识未在本知识库中找到，未用其他论文替代返回。",
                "backend": "exact_id_filter",
                "doi_status": doi_status,
                "evidences": [],
                "warnings": [f"指定标识 {missing_str} 未收录在本知识库中；请检查拼写或确认是否已下载入库。"],
                "query_log_id": 0,
            }

        # Case B: All found DOI(s) excluded by active filters -> NEVER substitute other papers!
        if not matched_docs and excluded_docs:
            ex0 = excluded_docs[0]
            return {
                "mode": mode,
                "status": "excluded_by_filters",
                "confidence": "none",
                "confidence_note": "指定论文被当前筛选条件排除，未用其他论文替代返回。",
                "backend": "exact_id_filter",
                "doi_status": doi_status,
                "excluded_target": {
                    "doc_id": ex0["doc_id"],
                    "doi": ex0["doi"],
                    "title": ex0["title"],
                    "local_file_version": ex0["local_file_version"],
                    "is_preprint": ex0["is_preprint"],
                    "reasons": ex0["excluded_reasons"],
                },
                "evidences": [],
                "warnings": [
                    f"已找到指定论文 {ex0['doi'] or ex0['doc_id']}，但因以下筛选条件被排除：{'; '.join(ex0['excluded_reasons'])}。如需查看该记录，请放宽对应选项。"
                ],
                "query_log_id": 0,
            }

        # Case C: User requested 2+ targets (EVEN if only 1 matched or passed filters!)
        if len(explicit_ids) >= 2:
            import math as _math

            per_doc_k = max(1, _math.ceil(k_final / max(1, len(matched_docs))))
            per_doc_lists: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
            sub_q = query_en.strip() if (query_en and query_en.strip()) else query
            eff_is_si = bool(filters["is_si"]) if "is_si" in filters else (False if not include_si else None)
            for md in matched_docs:
                rp = store.read_paper(
                    md["doc_id"],
                    query=sub_q,
                    is_si=eff_is_si,
                    limit=per_doc_k,
                )
                chunks = rp.get("chunks") or []
                # Only fallback to sequential read when NO SI filter was imposed
                if not chunks and eff_is_si is None:
                    rp2 = store.read_paper(md["doc_id"], is_si=None, limit=per_doc_k)
                    chunks = rp2.get("chunks") or []
                per_doc_lists.append((md, [_format_evidence(c, float(c.get("score") or 0.0)) for c in chunks]))

            interleaved: list[dict[str, Any]] = []
            for idx in range(max((len(lst) for _, lst in per_doc_lists), default=0)):
                for _, lst in per_doc_lists:
                    if idx < len(lst) and len(interleaved) < k_final:
                        interleaved.append(lst[idx])

            # Count actual returned evidences per doc & assign honest target_status
            ret_counts: dict[str, int] = {}
            for ev in interleaved:
                did_e = ev.get("doc_id") or ""
                ret_counts[did_e] = ret_counts.get(did_e, 0) + 1
            cand_counts = {md["doc_id"]: len(lst) for md, lst in per_doc_lists}
            for st in doi_status:
                if not st["found"] or st["excluded_reasons"]:
                    continue
                did_s = st["doc_id"]
                rc = ret_counts.get(did_s, 0)
                st["returned_evidences"] = rc
                if rc > 0:
                    st["target_status"] = "ok"
                elif cand_counts.get(did_s, 0) == 0:
                    st["target_status"] = "no_matching_chunks"
                else:
                    st["target_status"] = "truncated_by_top_k"

            incomplete = [st for st in doi_status if st["target_status"] != "ok"]
            if not interleaved:
                ov_status = "no_matches"
                ov_conf = "none"
                warns = ["指定对比的论文在当前筛选条件下均无匹配证据。"]
            elif not incomplete:
                ov_status = "ok"
                ov_conf = "high"
                warns = ["多篇论文对比已分别在各目标文档内独立取证并交错返回。"]
            else:
                ov_status = "partial"
                ov_conf = "low"
                reason_msgs = []
                for st in incomplete:
                    lbl = st["doi"] or st["query_id"]
                    ts = st["target_status"]
                    if ts == "not_found":
                        reason_msgs.append(f"{lbl} 未收录")
                    elif ts == "excluded_by_filters":
                        reason_msgs.append(f"{lbl} 被筛选条件排除（{'; '.join(st['excluded_reasons'])}）")
                    elif ts == "no_matching_chunks":
                        reason_msgs.append(f"{lbl} 在当前条件下无匹配原文（例如无本地 SI）")
                    elif ts == "truncated_by_top_k":
                        reason_msgs.append(f"{lbl} 受 top_k={k_final} 限制未分配到返回名额")
                warns = [f"仅部分完成多篇对比，以下目标未能返回证据：{'; '.join(reason_msgs)}。"]

            if interleaved:
                warns.append("关键数值与化学式请回原文核对；定位类型见 locator 字段。")
            return {
                "mode": "compare",
                "status": ov_status,
                "confidence": ov_conf,
                "confidence_note": "confidence 仅反映检索排序匹配度，不代表科学结论正确概率；请核对原文证据。",
                "backend": "multi_doc_compare",
                "doi_status": doi_status,
                "evidences": interleaved,
                "warnings": warns,
                "query_log_id": 0,
            }

        # Case D: Single target matched -> strict single-doc lock
        explicit_doc_id = matched_docs[0]["doc_id"]
        filters["doc_id"] = explicit_doc_id
        filters.pop("doi", None)

    q = rewrite(query, mode, query_en=query_en)
    variants = q["variants"]
    doc_types, supplement_manuals = _corpus_scope(
        query, query_en, filters, only_computational=only_computational
    )
    is_si_filter = bool(filters["is_si"]) if "is_si" in filters else None
    combined_q = f"{query} {query_en or ''}"
    is_specific_fact = bool(_SPECIFIC_FACT_RE.search(combined_q))

    bm25_top = int(rcfg["bm25_top"])
    vec_top = int(rcfg["vec_top"])
    rrf_k = float(rcfg["rrf_k"])
    w_bm25 = float(rcfg["bm25_weight"])
    w_vec = float(rcfg["vec_weight"])
    base_max_per_doc = int(rcfg["max_per_doc"])
    rerank_n = int(rrcfg["top_candidates"])

    # Stage 1: Chemical-aware SQLite FTS5 BM25 — fuse each variant separately
    bm25_best: dict[str, float] = {}
    bm25_lists: list[tuple[float, list[tuple[str, float]]]] = []
    has_en_variant = any(sum(ord(c) < 128 for c in v) / max(1, len(v)) > 0.75 for v in variants)
    for v in variants:
        hits = store.fts_search(
            v, limit=bm25_top, doc_types=doc_types,
            include_si=include_si, include_preprints=include_preprints,
            only_computational=only_computational, filters=filters,
        )
        if not hits:
            continue
        is_en_v = (sum(ord(c) < 128 for c in v) / max(1, len(v))) > 0.75
        v_weight = w_bm25 if (is_en_v or not has_en_variant) else (0.5 * w_bm25)
        bm25_lists.append((v_weight, hits))
        for cid, sc in hits:
            if sc > bm25_best.get(cid, -1e9):
                bm25_best[cid] = sc

    # Guarantee manual candidates are surfaced on mixed software + science queries
    if supplement_manuals and doc_types is None and not filters.get("doc_id") and not only_computational:
        man_q = query_en.strip() if (query_en and query_en.strip()) else query
        man_hits = store.fts_search(
            man_q, limit=8, doc_types={"manual"},
            include_si=True, include_preprints=True,
            only_computational=False, filters={k: v for k, v in filters.items() if k != "doc_type"},
        )
        if man_hits:
            bm25_lists.append((0.8 * w_bm25, man_hits))
            for cid, sc in man_hits:
                if sc > bm25_best.get(cid, -1e9):
                    bm25_best[cid] = sc

    best_bm25_score = max(bm25_best.values()) if bm25_best else 0.0

    # Stage 2: Dense vector search (strictly respects is_si_filter & only_computational)
    vidx = getattr(store, "index", None) or VectorIndex.get(store.package_root, cfg)
    vec_queries = [v for v in variants if v.strip()]
    if query_en and query_en.strip():
        vec_queries = [query_en.strip()] + [v for v in vec_queries if v != query_en.strip()]
    elif len(variants) > 1:
        en_vars = [v for v in variants[1:] if sum(ord(c) < 128 for c in v) / max(1, len(v)) > 0.75]
        if en_vars:
            vec_queries = en_vars + [v for v in vec_queries if v not in en_vars]

    vec_ranked: list[tuple[str, float]] = []
    if vidx.dense_available and not (filters.get("year") or filters.get("doi")):
        vec_ranked = vidx.search(
            vec_queries[:2], top_k=vec_top,
            doc_types=doc_types, include_si=include_si,
            include_preprints=include_preprints, only_computational=only_computational,
            doc_id_filter=str(filters["doc_id"]) if filters.get("doc_id") else None,
            is_si_filter=is_si_filter,
        )

    # Weighted RRF fusion
    fused: dict[str, float] = {}
    for v_weight, hits in bm25_lists:
        for rank, (cid, _) in enumerate(hits, start=1):
            fused[cid] = fused.get(cid, 0.0) + v_weight / (rrf_k + rank)
    for rank, (cid, _) in enumerate(vec_ranked, start=1):
        fused[cid] = fused.get(cid, 0.0) + w_vec / (rrf_k + rank)

    # Exact DOI fast-path fallback: if query is literally just a DOI string and FTS/vec returned 0 chunks
    if not fused and explicit_doc_id:
        fallback_rows = store.con.execute(
            "SELECT id FROM chunks WHERE doc_id=? AND is_reference=0 "
            + ("AND is_si=0 " if (not include_si or is_si_filter is False) else ("AND is_si=1 " if is_si_filter is True else ""))
            + "ORDER BY is_si ASC, page ASC, chunk_index ASC LIMIT ?",
            (explicit_doc_id, k_final),
        ).fetchall()
        for rank, r in enumerate(fallback_rows, start=1):
            fused[r["id"]] = 1.0 / rank

    if not fused:
        return {
            "mode": mode,
            "confidence": "none",
            "confidence_note": "confidence 仅表示检索匹配度，非结论正确概率。",
            "backend": "hybrid+rerank" if vidx.rerank_available else ("hybrid" if vidx.dense_available else "bm25_fts5"),
            "evidences": [],
            "warnings": ["未在知识库中找到符合当前筛选条件的相关依据。"],
            "query_log_id": 0,
        }

    fused_sorted = sorted(fused.items(), key=lambda x: -x[1])
    pool_ids = [cid for cid, _ in fused_sorted[: max(rerank_n * 2, 40)]]
    hydrated = store.get_chunks_by_ids(pool_ids)

    # Hard post-fusion filter enforcement (ZERO filter violations!)
    filtered_sorted = [
        (cid, sc) for cid, sc in fused_sorted
        if cid in hydrated and _row_passes_filters(
            hydrated[cid], filters, doc_types, include_si, include_preprints, only_computational
        )
    ]
    if not filtered_sorted:
        return {
            "mode": mode,
            "confidence": "none",
            "confidence_note": "confidence 仅表示检索匹配度，非结论正确概率。",
            "backend": "hybrid+rerank" if vidx.rerank_available else ("hybrid" if vidx.dense_available else "bm25_fts5"),
            "evidences": [],
            "warnings": ["未在知识库中找到满足全部筛选条件的依据。"],
            "query_log_id": 0,
        }

    # Merged Stage-2 Intra-Doc Retrieval (F01): preserves ALL Stage-1 candidates
    # AND promotes anchor chunks even if they were already in hydrated (rank > 20)!
    stage2_added_ids: list[str] = []
    if (
        is_specific_fact
        and not explicit_doc_id
        and not filters.get("doc_id")
        and mode != "compare"
    ):
        top_paper_docs: list[str] = []
        for cid, _ in filtered_sorted:
            row = hydrated[cid]
            if row.get("doc_type") == "paper" and row["doc_id"] not in top_paper_docs:
                top_paper_docs.append(row["doc_id"])
                if len(top_paper_docs) >= 2:
                    break
        s2_q = query_en.strip() if (query_en and query_en.strip()) else (vec_queries[0] if vec_queries else query)
        s2_anchors = re.findall(
            r"(?i)(?:every\s+\d+\s+frames|\b\d{1,4}(?:\.\d+)?\s*(?:ev|ry|ha|k|ps|fs|å|nm|amu)\b|"
            r"\b(?:sampling|frames|time\s*step|thermostat|hydrogen\s+mass|angle|cut[- ]?off|encut|"
            r"k[- ]?point|monkhorst|vacuum|potim|lclimb|eb_k|lsol|d_a_cutoff)\b)",
            s2_q,
        )
        s2_anchor_q = " ".join(dict.fromkeys(s2_anchors)) if s2_anchors else ""
        missing_from_hydrated: list[str] = []
        for did in top_paper_docs:
            s2_filters = {**filters, "doc_id": did}
            s2_cands: list[str] = []
            if s2_anchor_q:
                s2_anc = store.fts_search(
                    s2_anchor_q, limit=8, doc_types={"paper"},
                    include_si=include_si, include_preprints=include_preprints,
                    only_computational=only_computational, filters=s2_filters,
                )
                s2_cands.extend(cid for cid, _ in s2_anc[:6])
            s2_bm25 = store.fts_search(
                s2_q, limit=12, doc_types={"paper"},
                include_si=include_si, include_preprints=include_preprints,
                only_computational=only_computational, filters=s2_filters,
            )
            s2_cands.extend(cid for cid, _ in s2_bm25[:4])
            if vidx.dense_available and not filters.get("year"):
                s2_vec = vidx.search(
                    [s2_anchor_q or s2_q], top_k=8, doc_types={"paper"},
                    include_si=include_si, include_preprints=include_preprints,
                    only_computational=only_computational,
                    doc_id_filter=did, is_si_filter=is_si_filter,
                )
                s2_cands.extend(cid for cid, _ in s2_vec[:4])
            for cid in s2_cands:
                # DO NOT skip chunks already in hydrated — they may sit at RRF rank 21-40!
                if cid not in stage2_added_ids:
                    stage2_added_ids.append(cid)
                    if cid not in hydrated:
                        missing_from_hydrated.append(cid)
        if stage2_added_ids:
            stage2_added_ids = stage2_added_ids[:16]
            if missing_from_hydrated:
                s2_hyd = store.get_chunks_by_ids(missing_from_hydrated[:16])
                for cid, row in s2_hyd.items():
                    if _row_passes_filters(row, filters, doc_types, include_si, include_preprints, only_computational):
                        hydrated[cid] = row
            stage2_added_ids = [
                cid for cid in stage2_added_ids
                if cid in hydrated and _row_passes_filters(hydrated[cid], filters, doc_types, include_si, include_preprints, only_computational)
            ]

    # Small tie-break for official manuals when searching manuals/tutorials
    if doc_types == {"manual", "tutorial"} or supplement_manuals:
        sw_hit = [m.group(0).lower() for m in _SOFTWARE_RE.finditer(normalize_chem(combined_q).lower())]
        if sw_hit:
            adjusted = []
            for cid, sc in filtered_sorted:
                row = hydrated[cid]
                if row.get("doc_type") == "manual":
                    t_low = ((row.get("title") or "") + " " + (row.get("text") or "")).lower()
                    if any(sw in t_low for sw in sw_hit):
                        sc += 0.004
                adjusted.append((cid, sc))
            filtered_sorted = sorted(adjusted, key=lambda x: -x[1])

    # Build rerank candidate pool (dynamic per-doc cap before reranking)
    if explicit_doc_id or filters.get("doc_id"):
        pre_rr_cap = max(k_final, 20)
        pre_rr_limit = min(32, max(rerank_n, k_final))
    elif is_specific_fact:
        pre_rr_cap = 4
        pre_rr_limit = 16 if stage2_added_ids else rerank_n
    else:
        pre_rr_cap = base_max_per_doc
        pre_rr_limit = rerank_n

    rerank_ids = _apply_diversity(filtered_sorted, hydrated, max_per_doc=pre_rr_cap, limit=pre_rr_limit)
    # Append newly promoted Stage-2 chunks (cap total rerank batch <= 26 for fast latency)
    for cid in stage2_added_ids:
        if cid in hydrated and cid not in rerank_ids and len(rerank_ids) < 26:
            rerank_ids.append(cid)

    # Stage 3: Cross-encoder rerank (with CJK [UNK]-vs-[UNK] guard)
    cjk_re = re.compile(r"[\u4e00-\u9fff]+")
    if rrcfg.get("lang") == "multilingual":
        rerank_query = query
        skip_en_rr = False
        rr_texts = [
            f"{hydrated[cid].get('title', '')} | {hydrated[cid].get('section', '')}\n{(hydrated[cid].get('text') or '')[:1400]}"
            for cid in rerank_ids
        ]
    else:
        raw_rq = query_en.strip() if (query_en and query_en.strip()) else (vec_queries[0] if vec_queries else query)
        clean_rq = re.sub(r"\s+", " ", cjk_re.sub(" ", normalize_chem(raw_rq))).strip()
        ascii_toks = [t for t in re.findall(r"[A-Za-z0-9_]+", clean_rq) if len(t) >= 2]
        skip_en_rr = len(ascii_toks) < 2
        rerank_query = clean_rq
        rr_texts = [
            re.sub(
                r"\s+", " ",
                cjk_re.sub(" ", f"{hydrated[cid].get('title', '')} | {hydrated[cid].get('section', '')}\n{(hydrated[cid].get('text') or '')[:1400]}"),
            ).strip()
            for cid in rerank_ids
        ]

    rr_scores = (vidx.rerank(rerank_query, rr_texts) if (not skip_en_rr and vidx.rerank_available) else None)

    warnings: list[str] = []
    if skip_en_rr:
        from .tokenizer import _ZH_STOPWORDS

        zh_bgs = list(dict.fromkeys(
            query[i : i + 2] for i in range(len(query) - 1)
            if re.match(r"[\u4e00-\u9fff]{2}", query[i : i + 2]) and query[i : i + 2] not in _ZH_STOPWORDS
        ))
        top_text = (hydrated[rerank_ids[0]].get("title") or "") + " " + (hydrated[rerank_ids[0]].get("text") or "") if rerank_ids else ""
        matched_bgs = sum(1 for bg in zh_bgs if bg in top_text)
        ratio = matched_bgs / max(1, len(zh_bgs))
        if len(zh_bgs) >= 2 and (matched_bgs < 2 or ratio < 0.5):
            confidence = "none"
            final_pairs = []
            warnings.append("未在知识库中找到与问题核心概念匹配的可靠依据。")
        elif zh_bgs and matched_bgs == 0:
            confidence = "none"
            final_pairs = []
            warnings.append("未在知识库中找到与问题核心概念匹配的可靠依据。")
        else:
            confidence = "low"
            final_pairs = [(cid, ratio) for cid in rerank_ids[:k_final]]
            warnings.append("当前中文问题未提供英文专业词，仅基于词面重合返回候选证据；建议补充 query_en。")
    elif rr_scores is not None:
        scored_pairs = sorted(zip(rerank_ids, rr_scores), key=lambda x: -x[1])
        if doc_types == {"manual", "tutorial"} or supplement_manuals:
            sw_hit = [m.group(0).lower() for m in _SOFTWARE_RE.finditer(normalize_chem(combined_q).lower())]
            if sw_hit:
                adj_rr = []
                for cid, sc in scored_pairs:
                    row = hydrated[cid]
                    if row.get("doc_type") == "manual":
                        t_low = ((row.get("title") or "") + " " + (row.get("text") or "")).lower()
                        if any(sw in t_low for sw in sw_hit):
                            sc = min(1.0, sc + 0.05)
                    adj_rr.append((cid, sc))
                scored_pairs = sorted(adj_rr, key=lambda x: -x[1])
        top_score = scored_pairs[0][1] if scored_pairs else 0.0
        th_high = float(gcfg["rerank_high"])
        th_low = float(gcfg["rerank_low"])
        if explicit_doc_id:
            confidence = "high"
        elif top_score >= th_high:
            confidence = "high"
        elif top_score >= th_low:
            confidence = "low"
            warnings.append("检索置信度偏低，以下证据仅作候选参考，请核对原文。")
        else:
            confidence = "none"
            warnings.append("未检索到足够相关的可靠依据。")

        if confidence != "none":
            if explicit_doc_id or filters.get("doc_id"):
                final_pairs = scored_pairs[:k_final]
            else:
                post_cap = 4 if is_specific_fact else base_max_per_doc
                chosen_ids = _apply_diversity(
                    scored_pairs, hydrated, max_per_doc=post_cap, limit=k_final,
                    allow_overflow=(mode != "compare"),
                )
                sc_map = dict(scored_pairs)
                final_pairs = [(cid, sc_map[cid]) for cid in chosen_ids]
        else:
            final_pairs = []
    else:
        if vidx.degraded_reason or vidx.last_error:
            warnings.append(f"语义向量/重排已降级为精确词法检索（{vidx.degraded_reason or vidx.last_error}）。")
        else:
            warnings.append("当前使用精确词法检索模式。")
        th_high = float(gcfg["bm25_fallback_high"])
        th_low = float(gcfg["bm25_fallback_low"])
        if explicit_doc_id:
            confidence = "high"
        elif best_bm25_score >= th_high:
            confidence = "high"
        elif best_bm25_score >= th_low:
            confidence = "low"
            warnings.append("词法检索置信度偏低，建议补充英文专业术语或核对原文。")
        else:
            confidence = "none"
            warnings.append("未检索到足够相关的可靠依据。")
        final_pairs = [(cid, bm25_best.get(cid, fused.get(cid, 0.0))) for cid in rerank_ids[:k_final]] if confidence != "none" else []

    # Guard against fictional catalyst codes (Qzx9000, AB-1234), fake tags (ZZZFAKETAG), or missing facets
    if confidence != "none" and final_pairs and not explicit_doc_id:
        check_idents = _identifiers_to_verify(query)
        if check_idents:
            combined_norm = normalize_chem(" ".join(
                (hydrated[cid].get("title") or "") + " " + (hydrated[cid].get("text") or "")
                for cid, _ in final_pairs
            )).lower()
            missing = [ident for ident in check_idents if ident.lower() not in combined_norm]
            if missing:
                confidence = "none"
                final_pairs = []
                warnings = [f"查询中的关键标识 {', '.join(missing)} 未在检索结果中出现，未检索到可靠依据。"]

    # Check explicit facet / explicit-water mismatch on top evidence (F01 warning)
    if confidence != "none" and final_pairs:
        top_norm = normalize_chem((hydrated[final_pairs[0][0]].get("title") or "") + " " + (hydrated[final_pairs[0][0]].get("text") or "")).lower()
        missing_conds = []
        for m in _FACET_IDENT_RE.finditer(normalize_chem(query)):
            if m.group(0).lower() not in top_norm:
                missing_conds.append(m.group(0))
        if re.search(r"显式水|explicit\s+water", combined_q, re.I):
            if not re.search(r"explicit\s+water|explicit\s+solvent|h2o\s+molecule|water\s+molecule|water\s+layer", top_norm):
                missing_conds.append("显式水/explicit water")
        if missing_conds:
            warnings.append(f"首条证据未直接出现查询限定条件：{', '.join(dict.fromkeys(missing_conds))}；请勿将不同论文条件拼成同一算例。")

    evidences = [_format_evidence(hydrated[cid], sc) for cid, sc in final_pairs]
    for e in evidences:
        hydrated[e["block_id"]].pop("_raw_source_path", None)

    if evidences and any(e.get("is_si") for e in evidences):
        warnings.append("部分证据来自补充材料（SI，is_si=true），建议结合正文与 get_source(window=1) 核对完整条件。")
    if evidences and any(e.get("version_warning") for e in evidences):
        warnings.append("部分证据存在版本或 DOI 差异提醒，请查看每条证据的 version_warning / local_file_version。")
    if evidences:
        warnings.append("关键数值与化学式请用 get_source 或 read_paper 核对原文；定位类型见 locator 字段（DOCX 为切片段号非 Word 页码）。")

    return {
        "mode": mode,
        "confidence": confidence,
        "confidence_note": "confidence 仅反映检索排序匹配度，不代表科学结论正确概率；请核对原文证据。",
        "backend": "hybrid+rerank" if rr_scores is not None else ("hybrid" if vec_ranked else "bm25_fts5"),
        "stage2_used": bool(stage2_added_ids),
        "evidences": evidences,
        "warnings": warnings,
        "query_log_id": 0,
    }
