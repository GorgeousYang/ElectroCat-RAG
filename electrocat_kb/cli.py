from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__
from .retrieval import search_kb
from .retrieval.search import load_config
from .retrieval.vector_index import VectorIndex
from .store import Store


def _store() -> Store:
    root = Path(__file__).resolve().parent
    from .maintenance.runtime import reader
    return reader()


def main() -> None:
    p = argparse.ArgumentParser(prog="electrocat_kb")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("--en", default=None)
    ps.add_argument("--mode", default="auto")
    ps.add_argument("--top-k", type=int, default=8)
    ps.add_argument("--no-si", action="store_true")
    ps.add_argument("--no-preprints", action="store_true")
    ps.add_argument("--only-comp", action="store_true")

    pr = sub.add_parser("read")
    pr.add_argument("doc_id")
    pr.add_argument("--section", default="__outline__")
    pr.add_argument("--query", default=None)
    pr.add_argument("--source-file", default=None)
    pr.add_argument("--page", type=int, default=None)
    pr.add_argument("--si", action="store_true")
    pr.add_argument("--offset", type=int, default=0)
    pr.add_argument("--limit", type=int, default=10)

    pp = sub.add_parser("params")
    pp.add_argument("--field", default=None)
    pp.add_argument("--doc-id", default=None)
    pp.add_argument("--query", default=None)
    pp.add_argument("--si", action="store_true")
    pp.add_argument("--no-si", action="store_true")
    pp.add_argument("--no-preprints", action="store_true")
    pp.add_argument("--only-comp", action="store_true")
    pp.add_argument("--offset", type=int, default=0)
    pp.add_argument("--limit", type=int, default=30)

    sub.add_parser("smoke")
    sub.add_parser("audit")
    args = p.parse_args()

    store = _store()
    if args.cmd == "search":
        print(json.dumps(
            search_kb(
                store, args.query, mode=args.mode, query_en=args.en,
                include_si=not args.no_si, include_preprints=not args.no_preprints,
                only_computational=args.only_comp, top_k=args.top_k,
            ),
            ensure_ascii=False, indent=2,
        ))
    elif args.cmd == "read":
        print(json.dumps(
            store.read_paper(
                args.doc_id, section=args.section, page=args.page,
                is_si=True if args.si else None, source_file=args.source_file,
                query=args.query, offset=args.offset, limit=args.limit,
            ),
            ensure_ascii=False, indent=2,
        ))
    elif args.cmd == "params":
        filters = {}
        if args.doc_id:
            filters["doc_id"] = args.doc_id
        if args.si:
            filters["is_si"] = True
        res = store.query_params(
            fields=[args.field] if args.field else None,
            filters=filters or None,
            query_text=args.query,
            include_si=not args.no_si,
            include_preprints=not args.no_preprints,
            only_computational=args.only_comp,
            offset=args.offset,
            limit=args.limit,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "smoke":
        tests = [
            ("双电层模型怎么算零电荷电势 PZC", "electrical double layer potential of zero charge PZC"),
            ("CO2RR Cu constant potential explicit water", "CO2RR Cu constant potential explicit water"),
            ("VASPsol LSOL EB_K LAMBDA_D_K 怎么设置", "VASPsol LSOL EB_K LAMBDA_D_K"),
        ]
        t0 = time.perf_counter()
        ok = True
        for q, qen in tests:
            r = search_kb(store, q, query_en=qen)
            n = len(r.get("evidences", []))
            print(f"  [{r.get('backend')}|{r.get('confidence')}|n={n}] {q}")
            if n <= 0:
                print(f"  FAIL: no evidence for: {q}", file=sys.stderr)
                ok = False
        print(f"  total elapsed: {time.perf_counter() - t0:.2f}s")
        if not ok:
            raise SystemExit(1)
    elif args.cmd == "audit":
        root = Path(__file__).resolve().parent
        vi = store.index.health()
        dcols = store._doc_columns_present()
        ver_breakdown = (
            [dict(r) for r in store.con.execute("SELECT local_file_version, COUNT(*) n, SUM(is_preprint) preprints, SUM(has_si) with_si FROM docs WHERE is_canonical=1 AND doc_type='paper' GROUP BY local_file_version ORDER BY n DESC")]
            if "local_file_version" in dcols else []
        )
        info = {
            "version": __version__,
            "library_version": store.release,
            "docs_by_type": [dict(r) for r in store.con.execute("SELECT doc_type, COUNT(*) n, SUM(has_si) with_si, SUM(has_dft) with_dft, SUM(is_preprint) preprints FROM docs WHERE is_canonical=1 GROUP BY doc_type")],
            "paper_file_versions": ver_breakdown,
            "chunks_total": store.con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "chunks_si": store.con.execute("SELECT COUNT(*) FROM chunks WHERE is_si=1").fetchone()[0],
            "chunks_fts": store.con.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
            "params_by_field": [dict(r) for r in store.con.execute("SELECT field, COUNT(*) n, SUM(is_si) from_si FROM params GROUP BY field ORDER BY n DESC")],
            "vector_index": vi,
            "models_onnx": [str(p.relative_to(root / "models")) for p in (root / "models").rglob("*.onnx")],
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
