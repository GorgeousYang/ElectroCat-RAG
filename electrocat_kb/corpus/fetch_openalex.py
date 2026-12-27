"""Build a reproducible, deduplicated CO2RR literature corpus from OpenAlex.

This is a focused search over a named set of queries, not a systematic review.
It stores bibliographic records and abstracts. A record is NOT evidence that a
paper's full text has been read. Full-text acquisition and verification are
separate steps.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


QUERIES = [
    "electrochemical CO2 reduction explicit water DFT",
    "CO2 reduction solid-liquid interface constant potential molecular dynamics",
    "CO2 electroreduction copper gold silver cation effect DFT",
    "interfacial cation anion CO2 electroreduction electrode electrolyte",
    "hydrogen bond network water metal electrode CO2 reduction",
    "ab initio molecular dynamics electrode electrolyte CO2 reduction",
    "grand canonical DFT electrochemical interface CO2 reduction",
    "water in salt ionic liquid CO2 electroreduction",
    "CO2 reduction copper surface solvation DFT mechanism",
    "electrochemical double layer CO2 reduction cation",
    "halide anion effect copper CO2 electroreduction",
    "tin bismuth silver CO2 reduction explicit water DFT",
    "electrocatalytic interface grand canonical DFT constant potential review",
    "electrochemical CO2 reduction theoretical challenges review perspective",
    "computational hydrogen electrode limitations electrocatalysis",
    "microkinetic modeling electrochemical interface CO2 reduction",
    "implicit solvation explicit water metal electrode DFT",
    "machine learning interatomic potential electrode electrolyte interface",
]

API = "https://api.openalex.org/works"
SELECT = ",".join(
    [
        "id",
        "doi",
        "display_name",
        "publication_year",
        "publication_date",
        "type",
        "cited_by_count",
        "counts_by_year",
        "referenced_works",
        "authorships",
        "primary_location",
        "best_oa_location",
        "open_access",
        "abstract_inverted_index",
        "language",
        "topics",
    ]
)


def abstract_from_inverted(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    words: list[tuple[int, str]] = []
    for word, positions in index.items():
        words.extend((int(p), word) for p in positions)
    return " ".join(word for _, word in sorted(words))


def clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def normalize_doi(value: str | None) -> str:
    return clean(value).lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/")


def author_names(work: dict[str, Any]) -> str:
    out = []
    for a in work.get("authorships") or []:
        name = clean((a.get("author") or {}).get("display_name"))
        if name:
            out.append(name)
    return "; ".join(out[:40])


def journal(work: dict[str, Any]) -> str:
    loc = work.get("primary_location") or {}
    src = loc.get("source") or {}
    return clean(src.get("display_name"))


def pdf_url(work: dict[str, Any]) -> str:
    best = work.get("best_oa_location") or {}
    return clean(best.get("pdf_url"))


def landing_url(work: dict[str, Any]) -> str:
    best = work.get("best_oa_location") or {}
    return clean(best.get("landing_page_url"))


def relevance(work: dict[str, Any], abstract: str) -> float:
    """Prioritize CO2RR at electrified interfaces; keep adjacent mechanism work."""
    title = clean(work.get("display_name")).lower()
    body = f"{title} {abstract.lower()}"
    co2 = bool(re.search(r"\bco\s*2\s*(?:rr|r| reduction| electroreduction| electro-reduction)?\b|carbon dioxide", body))
    reduction = bool(re.search(r"reduc|electrocat|electrode|electrochemical|electroreduction", body))
    interface = bool(re.search(r"interface|double layer|electrolyte|explicit water|solvation|electrode|surface|adsorp", body))
    theory = bool(re.search(r"dft|density functional|molecular dynamics|aimd|ab initio|free energy|mechanis", body))
    if not (co2 and reduction):
        return 0.0
    score = 2.0
    score += 2.0 * interface
    score += 1.4 * theory
    if re.search(r"co\s*2\s*(?:rr|r| reduction| electroreduction| electro-reduction)", title):
        score += 1.0
    score += min(1.0, math.log1p(work.get("cited_by_count") or 0) / 5.0)
    year = work.get("publication_year") or 0
    if year >= 2018:
        score += 0.15
    return round(score, 4)


def recent_citations(work: dict[str, Any], current_year: int | None = None) -> int:
    """Count citations in the window 2023..current inclusive.

    This measures continuing use, not whether a method is still theoretically
    valid. It is deliberately narrower than total citations: a large lifetime
    count with no recent use does not keep a paper in the current-use set.
    """
    import datetime
    current_year = current_year or datetime.datetime.now().year
    return sum(int(r.get("cited_by_count") or 0) for r in (work.get("counts_by_year") or [])
               if 2023 <= int(r.get("year") or 0) <= current_year)


def contribution_role(work: dict[str, Any], abstract: str) -> str:
    """Assign a discovery label, not a claim of peer-review quality.

    The final current-use decision also requires explicit review. This first
    pass makes the reason for retaining a candidate visible to a reviewer.
    """
    title = clean(work.get("display_name")).lower()
    body = f"{title} {abstract.lower()}"
    typ = (work.get("type") or "").lower()
    if "review" in typ or re.search(r"\b(review|perspective|roadmap|tutorial|guide)\b", title):
        return "synthesis_or_guidance"
    if re.search(r"\b(method|framework|benchmark|protocol|reproducib|validation|constant[- ]potential|grand canonical|enhanced sampling)\b", body):
        return "method_or_benchmark"
    year = int(work.get("publication_year") or 0)
    recent = recent_citations(work)
    if year <= 2015 and recent >= 25:
        return "enduring_background"
    if recent >= 20:
        return "current_use"
    return "adjacent_or_emerging"


def expansion_queries(work: dict[str, Any]) -> list[str]:
    """Generate public, bounded scholarly searches from seed papers.

    No abstract or private note is sent. A paper's title plus a small set of
    method terms is enough to surface comparable and successor work. These are
    candidate queries; they do not determine inclusion automatically.
    """
    out = []
    title = re.sub(r"[\[\]()?:;\"']", " ", clean(work.get("display_name")))[:160]
    if title:
        out.append(title + " electrochemical interface")
    return out


def fetch(per_query: int = 100, min_year: int = 1990, max_records: int | None = None,
          seed_limit: int = 40) -> tuple[list[dict], dict]:
    seen: dict[str, dict[str, Any]] = {}
    seeds_by_id: dict[str, dict[str, Any]] = {}
    query_summary: list[dict[str, Any]] = []
    session = requests.Session()
    session.trust_env = False  # public metadata only; do not require a proxy
    session.headers.update({"User-Agent": "electrocat-kb/0.2 (public academic metadata research)"})
    for q_index, query in enumerate(QUERIES, start=1):
        params = {
            "search": query,
            "per-page": min(max(per_query, 1), 200),
            "filter": f"from_publication_date:{min_year}-01-01",
            "select": SELECT,
        }
        works = []
        error = None
        for attempt in range(3):
            try:
                r = session.get(API, params=params, timeout=60)
                r.raise_for_status()
                works = r.json().get("results", [])
                error = None
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:180]}"
                time.sleep(1.5 * (attempt + 1))
        if error:
            query_summary.append({"query": query, "ok": False, "error": error})
            print(f"[{q_index}/{len(QUERIES)}] ERROR {query}: {error[:70]}", flush=True)
            continue
        relevant = 0
        for work in works:
            abstract = abstract_from_inverted(work.get("abstract_inverted_index"))
            rel = relevance(work, abstract)
            if rel <= 0:
                continue
            # An identifier-only or title-only record with no abstract still
            # needs an explicit on-topic title; relevance already checks it.
            relevant += 1
            doi = normalize_doi(work.get("doi"))
            oid = clean(work.get("id")).rsplit("/", 1)[-1] or doi
            key = doi or oid
            prior = seen.get(key)
            if prior:
                prior["matched_queries"] = sorted(set(prior["matched_queries"] + [query]))
                prior["relevance"] = max(prior["relevance"], rel)
                continue
            seen[key] = {
                "record_id": oid or key,
                "doi": doi,
                "title": clean(work.get("display_name")),
                "abstract": abstract,
                "year": work.get("publication_year"),
                "publication_date": work.get("publication_date"),
                "authors": author_names(work),
                "journal": journal(work),
                "type": work.get("type"),
                "language": work.get("language"),
                "cited_by_count": work.get("cited_by_count") or 0,
                "counts_by_year": work.get("counts_by_year") or [],
                "recent_citations_since_2023": recent_citations(work),
                "contribution_role": contribution_role(work, abstract),
                "referenced_work_ids": work.get("referenced_works") or [],
                "open_access": work.get("open_access") or {},
                "oa_pdf_url": pdf_url(work),
                "oa_landing_url": landing_url(work),
                "source": "openalex",
                "source_url": f"https://openalex.org/{oid}" if oid else (f"https://doi.org/{doi}" if doi else ""),
                "relevance": rel,
                "matched_queries": [query],
                "has_abstract": bool(abstract),
            }
            if work.get("id"):
                seeds_by_id[clean(work.get("id"))] = seen[key]
        query_summary.append({"query": query, "ok": True, "returned": len(works), "relevant": relevant})
        print(f"[{q_index}/{len(QUERIES)}] {len(works)} returned, {relevant} relevant, corpus {len(seen)}", flush=True)
        time.sleep(0.35)
    # Second wave: query a limited set of the strongest on-topic records to
    # find successors and adjacent work. Old works are selected with a lower
    # year bound; continuing use is recorded separately from lifetime citations.
    # This broadens discovery without silently declaring every result valuable.
    # One-hop ancestry: look up a bounded number of works cited by the seed
    # papers whose references are actually available. An article being cited
    # often is a discovery lead; it is not proof of enduring scientific value.
    reference_ids: list[str] = []
    for seed_work in list(seen.values())[:max(seed_limit, 1)]:
        for rid in seed_work.get("referenced_work_ids") or []:
            if isinstance(rid, str) and rid.startswith("https://openalex.org/W"):
                reference_ids.append(rid)
    reference_ids = list(dict.fromkeys(reference_ids))[: max(60, seed_limit * 3)]
    if reference_ids:
        try:
            batch = "|".join(x.rsplit("/", 1)[-1] for x in reference_ids[:100])
            r = session.get(API, params={"filter": f"openalex_id:{batch}", "per-page": 100,
                                         "select": SELECT}, timeout=45)
            r.raise_for_status()
            ancestors = r.json().get("results", [])
            added = 0
            for work in ancestors:
                abstract = abstract_from_inverted(work.get("abstract_inverted_index"))
                rel = relevance(work, abstract)
                if rel <= 0:
                    continue
                doi = normalize_doi(work.get("doi"))
                oid = clean(work.get("id")).rsplit("/", 1)[-1] or doi
                key = doi or oid
                if key in seen:
                    continue
                year = int(work.get("publication_year") or 0)
                recent = recent_citations(work)
                role = contribution_role(work, abstract)
                # Keep old foundational work only with explicit continuing use
                # or a review/method role, rather than every high-lifetime work.
                if year and year < 2015 and recent < 25 and role not in {"synthesis_or_guidance", "method_or_benchmark"}:
                    continue
                seen[key] = {
                    "record_id": oid or key, "doi": doi, "title": clean(work.get("display_name")),
                    "abstract": abstract, "year": work.get("publication_year"),
                    "publication_date": work.get("publication_date"), "authors": author_names(work),
                    "journal": journal(work), "type": work.get("type"), "language": work.get("language"),
                    "cited_by_count": work.get("cited_by_count") or 0,
                    "counts_by_year": work.get("counts_by_year") or [],
                    "recent_citations_since_2023": recent,
                    "contribution_role": role,
                    "referenced_work_ids": work.get("referenced_works") or [],
                    "open_access": work.get("open_access") or {}, "oa_pdf_url": pdf_url(work),
                    "oa_landing_url": landing_url(work), "source": "openalex",
                    "source_url": f"https://openalex.org/{oid}" if oid else (f"https://doi.org/{doi}" if doi else ""),
                    "relevance": rel, "matched_queries": ["cited by a candidate seed paper"],
                    "has_abstract": bool(abstract),
                    "discovery_route": "one-hop cited reference from seed candidate",
                }
                added += 1
            query_summary.append({"kind": "cited_reference_expansion", "ok": True,
                                  "requested": len(reference_ids[:100]), "returned": len(ancestors),
                                  "added": added})
        except Exception as exc:
            query_summary.append({"kind": "cited_reference_expansion", "ok": False,
                                  "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
    seeds = sorted(seen.values(), key=lambda x: (-x["relevance"], -x.get("recent_citations_since_2023", 0)))[:seed_limit]
    queries = []
    for seed in seeds:
        queries.extend(expansion_queries(seed))
    for q_index, search in enumerate(dict.fromkeys(queries), start=1):
        try:
            r = session.get(API, params={"search": search, "per-page": min(max(per_query, 1), 30),
                                         "filter": f"from_publication_date:{min_year}-01-01", "select": SELECT},
                            timeout=35)
            r.raise_for_status()
            related = r.json().get("results", [])
        except Exception as exc:
            query_summary.append({"query": search, "kind": "seed_expansion", "ok": False,
                                  "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
            continue
        added = 0
        for work in related:
            abstract = abstract_from_inverted(work.get("abstract_inverted_index"))
            rel = relevance(work, abstract)
            if rel <= 0:
                continue
            doi = normalize_doi(work.get("doi"))
            oid = clean(work.get("id")).rsplit("/", 1)[-1] or doi
            key = doi or oid
            prior = seen.get(key)
            if prior:
                prior["matched_queries"] = sorted(set(prior["matched_queries"] + [search]))
                prior["relevance"] = max(prior["relevance"], rel)
                continue
            seen[key] = {
                "record_id": oid or key, "doi": doi, "title": clean(work.get("display_name")),
                "abstract": abstract, "year": work.get("publication_year"),
                "publication_date": work.get("publication_date"), "authors": author_names(work),
                "journal": journal(work), "type": work.get("type"), "language": work.get("language"),
                "cited_by_count": work.get("cited_by_count") or 0,
                "counts_by_year": work.get("counts_by_year") or [],
                "recent_citations_since_2023": recent_citations(work),
                "contribution_role": contribution_role(work, abstract),
                "referenced_work_ids": work.get("referenced_works") or [],
                "open_access": work.get("open_access") or {}, "oa_pdf_url": pdf_url(work),
                "oa_landing_url": landing_url(work), "source": "openalex",
                "source_url": f"https://openalex.org/{oid}" if oid else (f"https://doi.org/{doi}" if doi else ""),
                "relevance": rel, "matched_queries": [search], "has_abstract": bool(abstract),
            }
            added += 1
        query_summary.append({"query": search, "kind": "seed_expansion", "ok": True,
                              "returned": len(related), "added": added})
        if q_index % 8 == 0 or q_index == len(dict.fromkeys(queries)):
            print(f"[seed {q_index}/{len(dict.fromkeys(queries))}] corpus {len(seen)}", flush=True)
        time.sleep(0.15)
    # One-hop forward citation graph: retrieve works that cite the strongest
    # candidates. This finds successors from the last few years that keyword
    # search may miss. The `cites:` filter is an identifier relation, not a
    # quality score. Every returned record still passes the same topic filter.
    # OpenAlex does not allow OR between `cites:` filters. Use one valid
    # single-paper relation per request, bounded to the strongest candidates.
    forward_added = 0
    forward_returned = 0
    forward_requested = 0
    for forward_seed in reference_ids[:max(5, min(20, seed_limit))]:
        forward_requested += 1
        try:
            r = session.get(API, params={"filter": f"cites:{forward_seed.rsplit('/', 1)[-1]}",
                                         "per-page": 100, "select": SELECT}, timeout=45)
            r.raise_for_status()
            successors = r.json().get("results", [])
            forward_returned += len(successors)
            added = 0
            for work in successors:
                abstract = abstract_from_inverted(work.get("abstract_inverted_index"))
                rel = relevance(work, abstract)
                if rel <= 0:
                    continue
                doi = normalize_doi(work.get("doi"))
                oid = clean(work.get("id")).rsplit("/", 1)[-1] or doi
                key = doi or oid
                if key in seen:
                    continue
                seen[key] = {
                    "record_id": oid or key, "doi": doi, "title": clean(work.get("display_name")),
                    "abstract": abstract, "year": work.get("publication_year"),
                    "publication_date": work.get("publication_date"), "authors": author_names(work),
                    "journal": journal(work), "type": work.get("type"), "language": work.get("language"),
                    "cited_by_count": work.get("cited_by_count") or 0,
                    "counts_by_year": work.get("counts_by_year") or [],
                    "recent_citations_since_2023": recent_citations(work),
                    "contribution_role": contribution_role(work, abstract),
                    "referenced_work_ids": work.get("referenced_works") or [],
                    "open_access": work.get("open_access") or {}, "oa_pdf_url": pdf_url(work),
                    "oa_landing_url": landing_url(work), "source": "openalex",
                    "source_url": f"https://openalex.org/{oid}" if oid else (f"https://doi.org/{doi}" if doi else ""),
                    "relevance": rel, "matched_queries": ["one-hop forward citation from seed candidate"],
                    "has_abstract": bool(abstract),
                    "discovery_route": "one-hop citing work from seed candidate",
                }
                added += 1
            forward_added += added
        except Exception as exc:
            query_summary.append({"kind": "citing_work_expansion", "seed": forward_seed,
                                  "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
    if forward_requested:
        query_summary.append({"kind": "citing_work_expansion", "ok": True, "requested": forward_requested,
                              "returned": forward_returned, "added": forward_added})
    # Select by topical relevance, then recency as a small tie-breaker. Keep a
    # little headroom so adjacent method papers are not drowned by one hot topic.
    records = sorted(
        seen.values(),
        key=lambda x: (-float(x["relevance"]), -(int(x.get("year") or 0)), -(int(x.get("cited_by_count") or 0))),
    )
    if max_records is not None:
        records = records[:max_records]
    # Preserve previously discovered candidates when a fresh build has a
    # transient query failure. The old and new union is deduplicated by DOI;
    # current metrics are recomputed from the union, not copied from the old
    # manifest. This prevents a timeout from silently shrinking the corpus.
    old_path = Path(__file__).resolve().parent.parent / "data" / "corpus" / "openalex_records.jsonl"
    if old_path.is_file():
        old = {}
        try:
            for line in old_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    key = normalize_doi(r.get("doi") or "") or r.get("record_id") or ""
                    if key:
                        old[key] = r
        except Exception:
            old = {}
        merged = {normalize_doi(r.get("doi") or "") or r.get("record_id") or "": r for r in records}
        for key, r in old.items():
            if key not in merged:
                merged[key] = r
        records = sorted(merged.values(), key=lambda x: (-float(x.get("relevance") or 0), -(int(x.get("year") or 0))))
        if max_records is not None:
            records = records[:max_records]
    stats = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source": "OpenAlex Works API",
        "selection": "focused query set; not a systematic review; abstracts are separate from full text",
        "recent_use_window": "2023..current year; bibliometric proxy only; not scientific validation",
        "contribution_roles": dict(Counter(x.get("contribution_role") for x in records)),
        "recently_cited_records": sum(int(x.get("recent_citations_since_2023") or 0) > 0 for x in records),
        "queries": query_summary,
        "unique_relevant": len(seen),
        "selected": len(records),
        "with_abstract": sum(bool(x["has_abstract"]) for x in records),
        "with_oa_pdf_url": sum(bool(x["oa_pdf_url"]) for x in records),
        "by_year": dict(sorted(Counter(x.get("year") for x in records).items(), key=lambda kv: (kv[0] is None, kv[0]))),
    }
    return records, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "corpus"))
    ap.add_argument("--per-query", type=int, default=100)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--min-year", type=int, default=1990)
    ap.add_argument("--seed-limit", type=int, default=40)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, stats = fetch(args.per_query, args.min_year, args.max_records, args.seed_limit)
    if not records:
        raise SystemExit("no records fetched; previous files left untouched")
    records_path = out / "openalex_records.jsonl"
    tmp = records_path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")
    tmp.replace(records_path)
    (out / "corpus_manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("unique_relevant", "selected", "with_abstract", "with_oa_pdf_url")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
