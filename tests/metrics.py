"""Recompute the published metrics from per-question observations, without the full corpus."""
from pathlib import Path
import json
import statistics

root = Path(__file__).resolve().parents[1]
runs = json.loads((root / "docs/results.json").read_text("utf8"))
cases = [json.loads(s) for s in (root / "electrocat_kb/eval/gold_eval_v3.jsonl").read_text("utf8").splitlines()]
for name, run in runs.items():
    rows = run["rows"]
    assert len(rows) == len(cases) == 25
    assert all(r["id"] == i and r["type"] == c["type"] for i, (c, r) in enumerate(zip(cases, rows), 1))
    fact = [r for r in rows if r["type"] == "fact"]
    assert len(fact) == 7
    assert sum(bool(r["rank"]) for r in fact) == run["hits"]
    assert sum(bool(r["term_rank"]) for r in fact) == run["term_hits"]
    assert round(sum(1/r["rank"] for r in fact if r["rank"]) / len(fact), 3) == run["mrr"]
    assert statistics.median(r["seconds"] for r in rows[:18]) == run["median_s"]
    print(name, "DOI", run["hits"], "DOI+terms", run["term_hits"], "MRR", run["mrr"], "median", run["median_s"])
    for types in [("manual", "topic"), ("stat",), ("refusal",), ("oos_check",)]:
        part = [r for r in rows if r["type"] in types]
        print("/".join(types), sum(r["pass"] for r in part), "/", len(part))
