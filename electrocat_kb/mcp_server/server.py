"""Read-only MCP stdio server (JSON-RPC 2.0) for ElectroCat.

Run: python -m electrocat_kb.mcp_server.server
Default offline read-only tools (6):
  search_kb, search_catalog, query_params, list_tutorial_resources, get_source, read_paper.
Personal import and library updates run separately through electrocat_kb.maintenance.
`search_web` is disabled by default; set ELECTROCAT_ENABLE_WEB=1 only if intentionally enabled.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .. import __version__
from ..retrieval.search import search_kb
from ..store.sqlite_store import Store

ROOT = Path(__file__).resolve().parent.parent
from ..maintenance.runtime import snapshot, annotate
WEB_ENABLED = os.environ.get("ELECTROCAT_ENABLE_WEB") == "1"


def _add_local_links(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add clickable local links for existing evidence paths without inventing files."""
    for row in rows:
        path = row.get("path") or row.get("resolved_path")
        if not path:
            continue
        p = Path(path)
        if not p.is_file():
            continue
        uri = p.resolve().as_uri()
        row["local_link"] = uri
        if p.suffix.lower() == ".pdf":
            row["pdf_link"] = uri
    return rows


_BASE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_kb",
        "description": (
            "只读检索本地电催化知识库（CO2RR 固液界面论文正文、补充材料 SI、VASP/VASPsol/VTST/VMD/MDAnalysis 官方手册及教程）。"
            "仅用于检索。存进电子猫、更新电子猫按 Skill 调用本机维护程序。"
            "若问题为中文，建议同时传入规范英文学术检索词 `query_en` 以提高召回与重排精度。"
            "confidence 仅反映检索匹配度而非结论正确概率；关键数值与版本请结合 locator 与 version_warning 核对原文。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "原始问题（中英文均可）"},
                "query_en": {"type": "string", "description": "可选：规范英文检索词/化学式（强烈建议中文问题时传入）"},
                "mode": {"type": "string", "enum": ["auto", "term", "explain", "compare", "stat"]},
                "include_preprints": {"type": "boolean", "description": "是否包含预印本，默认 true"},
                "only_computational": {"type": "boolean", "description": "是否仅返回含 DFT/VASP/AIMD 等计算内容的论文（排除手册与教程），默认 false"},
                "include_si": {"type": "boolean", "description": "是否包含补充材料（SI）分块，默认 true"},
                "top_k": {"type": "integer", "description": "返回证据条数（1–20，默认 8）"},
                "filters": {"type": "object", "description": "精确筛选：doc_id, doc_type, is_si, field, verified, year, doi"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_catalog",
        "description": "检索文献目录层（题名/摘要/开放链接），用于发现论文；不能替代正文或 SI 证据。无文本匹配时返回空。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "year_from": {"type": "integer"},
                "year_to": {"type": "integer"},
                "only_oa": {"type": "boolean"},
                "only_abstract": {"type": "boolean"},
                "include_history": {"type": "boolean"},
                "include_adjacent": {"type": "boolean"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "query_params",
        "description": (
            "按计算参数字段筛选论文（含正文与 SI：泛函、色散、截断能 eV/Ry/Ha、k 点、"
            "水分子数 water_molecule_count / 水层数 water_layer_count / 水层厚度 water_thickness_A / 配位数 solvation_coordination、"
            "真空层、带参比电极电位、溶剂模型、软件）。"
            "返回完整 coverage（含目标字段有效覆盖分母与缺失 SI 出版社清单），并区分 unsupported_conditions 与 no_matches。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "fields": {"type": "array", "items": {"type": "string"}},
                "query": {"type": "string", "description": "可选：关键词筛选（如 RPBE、VASPsol、RHE、400 eV）"},
                "is_si": {"type": "boolean", "description": "可选：仅看 SI 或仅看正文"},
                "include_si": {"type": "boolean", "description": "是否包含 SI 候选，默认 true"},
                "include_preprints": {"type": "boolean", "description": "是否包含预印本，默认 true"},
                "only_computational": {"type": "boolean", "description": "是否仅限含 DFT/AIMD 论文，默认 false"},
                "ref_electrode": {"type": "string", "description": "可选：参比电极（RHE, SHE, NHE, SCE, Ag/AgCl）"},
                "filters": {"type": "object"},
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
            },
        },
    },
    {
        "name": "list_tutorial_resources",
        "description": "列出尚未取得正文的教程链接发现线索，不含正文，不能作技术依据。",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}},
    },
    {
        "name": "get_source",
        "description": "按 block_id 取回完整原文块及出处元数据。window=1..3 严格在同一文档、同一来源文件（SI 不跨附件）内扩展前后相邻块。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "block_id": {"type": "string"},
                "window": {"type": "integer", "description": "前后扩展相邻块数（0–3，默认 0）"},
            },
            "required": ["block_id"],
        },
    },
    {
        "name": "read_paper",
        "description": (
            "按 doc_id（或 DOI）浏览某篇论文的目录、整节内容或执行文档内全块级搜索。"
            "传 section='__outline__' 查看全部章节、页码范围及 SI 文件归属清单；"
            "传 section='SI' 自动筛选 SI 块；传 query='...' 可不依赖章节标签直接在该论文正文+SI 内搜索。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "文档 ID 或 DOI"},
                "section": {"type": "string", "description": "章节关键字（或 '__outline__' 查看目录，'SI' 读取全部附挂 SI）"},
                "query": {"type": "string", "description": "可选：在本文全部正文与 SI 块内按问题检索"},
                "source_file": {"type": "string", "description": "可选：按文件名筛选特定 SI 附件"},
                "page": {"type": "integer", "description": "可选：指定页码/段号"},
                "is_si": {"type": "boolean", "description": "可选：true 仅读 SI，false 仅读正文"},
                "offset": {"type": "integer", "description": "分页偏移，默认 0"},
                "limit": {"type": "integer", "description": "最多返回块数（1–25，默认 10）"},
            },
            "required": ["doc_id"],
        },
    },
]

_WEB_TOOL: dict[str, Any] = {
    "name": "search_web",
    "description": "（需显式开启 ELECTROCAT_ENABLE_WEB=1）联网检索公开文献元数据（OpenAlex）。只发送白名单学术术语。",
    "inputSchema": {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    },
}

TOOLS: list[dict[str, Any]] = list(_BASE_TOOLS) + ([_WEB_TOOL] if WEB_ENABLED else [])
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {t["name"]: t["inputSchema"] for t in TOOLS}
for schema in _TOOL_SCHEMAS.values():
    schema["properties"]["include_personal"] = {"type":"boolean", "default":True, "description":"设为 false 仅查主库"}


def _filter_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    allowed = {"doc_id", "doc_type", "is_si", "field", "verified", "year", "doi", "ref_electrode", "value"}
    return {k: v for k, v in (filters or {}).items() if k in allowed and isinstance(v, (str, int, float, bool))}


def _validate_args(tool_name: str, args: dict[str, Any]) -> str | None:
    schema = _TOOL_SCHEMAS[tool_name]
    for req in schema.get("required") or []:
        if req not in args or args[req] is None:
            return f"missing required argument: {req}"
    props = schema.get("properties") or {}
    for k, v in args.items():
        spec = props.get(k)
        if not spec or v is None:
            continue
        typ = spec.get("type")
        if typ == "string" and not isinstance(v, str):
            return f"argument '{k}' must be a string"
        if typ == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
            return f"argument '{k}' must be an integer"
        if typ == "boolean" and not isinstance(v, bool):
            return f"argument '{k}' must be a boolean"
        if typ == "object" and not isinstance(v, dict):
            return f"argument '{k}' must be an object"
        if typ == "array" and not isinstance(v, list):
            return f"argument '{k}' must be an array"
        if "enum" in spec and v not in spec["enum"]:
            return f"argument '{k}' must be one of {spec['enum']}"
    if tool_name == "search_kb" and not args["query"].strip():
        return "argument 'query' must be non-empty"
    if tool_name == "read_paper" and not args["doc_id"].strip():
        return "argument 'doc_id' must be non-empty"
    if tool_name == "get_source" and not args["block_id"].strip():
        return "argument 'block_id' must be non-empty"
    return None


def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    with snapshot(args.get("include_personal",True)) as store:
        result = _call(name, args, store)
        result["library_version"] = store.release
        return annotate(result, store)


def _call(name: str, args: dict[str, Any], STORE: Store) -> dict[str, Any]:
    if name == "search_kb":
        res = search_kb(
            STORE,
            args["query"],
            mode=args.get("mode", "auto"),
            filters=_filter_filters(args.get("filters")),
            query_en=args.get("query_en"),
            include_preprints=bool(args.get("include_preprints", True)),
            only_computational=bool(args.get("only_computational", False)),
            include_si=bool(args.get("include_si", True)),
            top_k=args.get("top_k"),
        )
        if res.get("mode") != "stat":
            res["evidences"] = _add_local_links(res.get("evidences") or [])
        else:
            res["evidences"] = _add_local_links(res.get("evidences") or [])
        return res
    if name == "search_catalog":
        from ..corpus.load_corpus import search_catalog

        return search_catalog(
            STORE,
            args["query"],
            year_from=args.get("year_from"),
            year_to=args.get("year_to"),
            only_oa=bool(args.get("only_oa")),
            only_abstract=bool(args.get("only_abstract")),
            include_history=bool(args.get("include_history")),
            include_adjacent=bool(args.get("include_adjacent")),
            limit=max(1, min(int(args.get("limit", 10)), 50)),
        )
    if name == "query_params":
        f = _filter_filters(args.get("filters"))
        if "is_si" in args:
            f["is_si"] = bool(args["is_si"])
        if args.get("ref_electrode"):
            f["ref_electrode"] = str(args["ref_electrode"])
        res = STORE.query_params(
            fields=args.get("fields"),
            filters=f or None,
            query_text=args.get("query"),
            include_si=bool(args.get("include_si", True)),
            include_preprints=bool(args.get("include_preprints", True)),
            only_computational=bool(args.get("only_computational", False)),
            limit=int(args.get("limit", 60)),
            offset=int(args.get("offset", 0)),
        )
        res["rows"] = _add_local_links(res.get("rows") or [])
        return res
    if name == "list_tutorial_resources":
        q = str(args.get("query") or "").strip()
        like = "%" + q + "%"
        rows = STORE.con.execute(
            "SELECT title,url,author,channel,topic,access_status,note FROM tutorial_resources "
            "WHERE ?='' OR title LIKE ? OR topic LIKE ? ORDER BY id LIMIT ?",
            (q, like, like, max(1, min(int(args.get("limit", 20)), 50))),
        ).fetchall()
        return {"evidence_level": "discovery_only", "note": "仅链接线索，正文未取得；不能作为技术证据", "resources": [dict(r) for r in rows]}
    if name == "get_source":
        window = max(0, min(int(args.get("window", 0) or 0), 3))
        if window == 0:
            row = STORE.get_chunk(args["block_id"])
            if not row:
                return {"error": "block not found"}
            row.pop("_raw_source_path", None)
            return _add_local_links([row])[0]
        res = STORE.get_chunk_with_window(args["block_id"], window=window)
        if not res:
            return {"error": "block not found"}
        _add_local_links([res["target"]])
        _add_local_links(res["prev_chunks"])
        _add_local_links(res["next_chunks"])
        return res
    if name == "read_paper":
        res = STORE.read_paper(
            args["doc_id"],
            section=args.get("section"),
            page=args.get("page"),
            is_si=args.get("is_si"),
            source_file=args.get("source_file"),
            query=args.get("query"),
            offset=int(args.get("offset", 0)),
            limit=int(args.get("limit", 10)),
        )
        if "chunks" in res:
            _add_local_links(res["chunks"])
        return res
    if name == "search_web":
        if not WEB_ENABLED:
            raise ValueError("search_web is disabled in offline read-only mode (set ELECTROCAT_ENABLE_WEB=1 to enable)")
        from ..ingest.openalex_fetch import search_openalex

        q = _public_query(args["query"])
        limit = max(1, min(int(args.get("limit", 5)), 10))
        if not q:
            return {
                "ok": False, "blocked": True, "snippets": [],
                "note": "查询未通过外发检查：只允许公开学术术语和标识符，不能包含私密信息或自然语言自由文本。",
            }
        _audit({"tool": "search_web", "event": "request", "sent_query": q,
                "raw_query_sha256": hashlib.sha256(args["query"].encode("utf-8")).hexdigest(), "limit": limit})
        rows = search_openalex(q, per_page=limit)
        out = [{"title": w.get("title"), "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                "year": w.get("publication_year"), "cited_by": w.get("cited_by_count")} for w in rows]
        _audit({"tool": "search_web", "event": "response", "sent_query": q,
                "raw_query_sha256": hashlib.sha256(args["query"].encode("utf-8")).hexdigest(), "n_results": len(out)})
        return {"ok": True, "snippets": out, "sent_query": q, "note": "公开文献元数据，不会自动入库"}
    raise ValueError(f"unknown tool: {name}")


_SECRET_LIKE = re.compile(
    r"(?i)(?:password|passwd|pwd|secret|token|api[_ -]?key|bearer|authorization|"
    r"账号|密码|口令|密钥|令牌|组内|未发表|内部数据|私有|private|confidential|"
    r"[A-Z]:\\|\\\\[\w.-]+\\|https?://|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
    r"(?<!\d)(?:10|127|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}(?!\d)|"
    r"\b(?:sk|ghp|gho|github_pat|xox[baprs])[-_][A-Za-z0-9_-]{8,})"
)
_ALLOWED_ACADEMIC = re.compile(
    r"(?i)(?:\bco2(?:rr|r| reduction| electroreduction)?\b|\bcarbon dioxide\b|\belectrocat\w*\b|\belectrode\b|\belectrolyte\b|"
    r"\binterface\b|\binterfacial\b|\bwater\b|\bhydrogen bond\w*\b|\bcation\w*\b|\banion\w*\b|\bhalide\w*\b|"
    r"\bconstant[- ]potential\b|\bab initio\b|\bmolecular dynamics\b|\bAIMD\b|\bDFT\b|\bPBE0?\b|\bRPBE\b|\bSCAN\b|\br2SCAN\b|\bBEEF-vdW\b|\bHSE06\b|\bB3LYP\b|"
    r"\bdispersion\b|\bD3BJ\b|\bD3\b|\bD4\b|\bbasis set\b|\bcut[- ]?off\b|\bvacuum\b|\badsor\w*\b|\bdesor\w*\b|\bfree energy\b|"
    r"\bbarrier\b|\boverpotential\b|\bpotential\b|\bcharge\b|\bsimulation\b|\bconvergence\b|\bmethanol\b|\bformate\b|"
    r"\bethylene\b|\bethanol\b|\b(?:Au|Ag|Cu|Sn|Ni)\b|\b(?:111|110|100)\b|\bVASPsol\b|\bVASP\b|\bVASPKIT\b|\bCP2K\b|\bGPAW\b|"
    r"10\.\d{4,9}/\S+|[A-Za-z]{1,6}\(\d{3}\))"
)


def _public_query(raw: str) -> str:
    s = raw.strip()
    if not s or len(s) > 600 or _SECRET_LIKE.search(s):
        return ""
    matches = [m.group(0) for m in _ALLOWED_ACADEMIC.finditer(s)]
    concepts = [m for m in matches if not (m.replace("(", "").replace(")", "").replace("-", "").isdigit() or re.fullmatch(r"Au|Ag|Cu|Sn|Ni|111|110|100", m, re.I))]
    if not concepts:
        return ""
    seen: list[str] = []
    for m in matches:
        m = re.sub(r"\s+", " ", m).strip()
        if m and m.lower() not in seen:
            seen.append(m.lower())
    clean = " ".join(seen[:12])
    if not clean or not all(ord(c) < 128 for c in clean):
        return ""
    return clean


def _audit(event: dict[str, Any]) -> None:
    if not WEB_ENABLED:
        return
    log = ROOT / "data" / "network_audit.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    event = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _rpc_error(mid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def handle(msg: Any) -> dict[str, Any] | None:
    if not isinstance(msg, dict):
        return _rpc_error(None, -32600, "Invalid Request: expected JSON object")
    method = msg.get("method")
    if not isinstance(method, str) or not method:
        return _rpc_error(msg.get("id"), -32600, "Invalid Request: missing or non-string method")
    has_id = "id" in msg
    mid = msg.get("id")

    # JSON-RPC 2.0 notifications (no 'id' member) must never emit a response
    if not has_id or method.startswith("notifications/"):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "electrocat-kb", "version": __version__ + "-readonly"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params")
        if not isinstance(params, dict):
            return _rpc_error(mid, -32602, "Invalid params: expected object")
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or tool_name not in _TOOL_SCHEMAS:
            return _rpc_error(mid, -32602, f"Unknown tool: {tool_name}")
        raw_args = params.get("arguments")
        if raw_args is None:
            tool_args: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            tool_args = raw_args
        else:
            return _rpc_error(mid, -32602, "Invalid params: 'arguments' must be an object")
        verr = _validate_args(tool_name, tool_args)
        if verr:
            return _rpc_error(mid, -32602, f"Invalid params: {verr}")
        try:
            res = call_tool(tool_name, tool_args)
            is_err = isinstance(res, dict) and bool(res.get("error"))
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                    **({"isError": True} if is_err else {}),
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    return _rpc_error(mid, -32601, f"Method not found: {method}")


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps(_rpc_error(None, -32700, "Parse error"), ensure_ascii=False), flush=True)
            continue
        try:
            resp = handle(msg)
        except Exception as exc:
            resp = _rpc_error(None, -32603, f"Internal error: {type(exc).__name__}: {exc}")
        if resp is not None:
            print(json.dumps(resp, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
