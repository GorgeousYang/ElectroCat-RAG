"""Compare lexical-only and configured retrieval on the same local main index."""
from pathlib import Path
import json
import statistics
import time
from types import SimpleNamespace
from electrocat_kb.maintenance.runtime import snapshot
from electrocat_kb.retrieval.search import search_kb


def norm(text):
    return ' '.join(str(text).casefold().split())


def run(store, case, i):
    t = time.perf_counter()
    result = search_kb(store, case["question"], query_en=case.get("query_en"), top_k=8)
    elapsed = time.perf_counter()-t
    hits = result["evidences"]
    row = dict(id=i, type=case["type"], count=len(hits), backend=result["backend"], seconds=round(elapsed,3))
    if case["type"] == "fact":
        target = [(j, e) for j, e in enumerate(hits, 1) if norm(e.get("doi")) == case["expected_doi"]]
        row["rank"] = target[0][0] if target else None
        row["term_rank"] = next((j for j,e in target if all(norm(s) in norm(e["text"]) for s in case["expected_fact_terms"])),None)
    elif case["type"] == "refusal":
        row["pass"] = not hits
    elif case["type"] == "stat":
        row["pass"] = bool(hits) and all(e.get("field")==case["expected_param_field"] and norm(e.get("value"))==case["expected_param_value"] for e in hits)
    elif case["type"] == "oos_check":
        row["pass"] = bool(hits) and all(store.con.execute("select is_reference from chunks where id=?", (e["block_id"],)).fetchone()[0]==0 for e in hits)
    else:
        row["pass"] = any((not case.get("expected_source_type") or e["source_type"]==case["expected_source_type"]) and all(norm(s) in norm(e["text"]) for s in case["expected_terms"]) for e in hits)
    return row


def main():
    cases = [json.loads(line) for line in Path(__file__).with_name("gold_eval_v3.jsonl").read_text("utf8").splitlines() if line.strip()]
    report = {}
    with snapshot(include_personal=False) as store:
        idx = store.index
        for label, index in [("lexical", SimpleNamespace(dense_available=False,rerank_available=False, degraded_reason="", last_error="")), ("configured", idx)]:
            store.index = index
            rows = [run(store,q,i) for i,q in enumerate(cases,1)]
            facts = [r for r in rows if r["type"]=="fact"]
            report[label] = dict(hits=sum(bool(r["rank"]) for r in facts),
                term_hits=sum(bool(r["term_rank"]) for r in facts),
                mrr=round(sum(1/r["rank"] for r in facts if r["rank"])/len(facts),3),
                median_s=statistics.median(r["seconds"] for r in rows[:18]),rows=rows)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
