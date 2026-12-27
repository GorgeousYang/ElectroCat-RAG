from __future__ import annotations

import json
import re
import time
from pathlib import Path

import requests

API = "https://api.openalex.org/works"


def search_openalex(query: str, per_page: int = 25, from_year: int = 2015) -> list[dict]:
    params = {
        "search": query, "per-page": min(per_page, 50), "filter": f"from_publication_date:{from_year}-01-01",
        "select": "id,doi,title,publication_year,cited_by_count,open_access,primary_location,authorships",
    }
    r = requests.get(API, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("results", [])


def open_pdf_url(work: dict) -> str | None:
    oa = work.get("open_access") or {}
    return oa.get("oa_url") or None


def fetch_oa(query: str, out_dir: str | Path, limit: int = 10, from_year: int = 2015) -> list[dict]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for w in search_openalex(query, per_page=limit * 2, from_year=from_year):
        url = open_pdf_url(w)
        if not url:
            continue
        doi = (w.get("doi") or "").replace("https://doi.org/", "")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", doi or w.get("id", "paper").split("/")[-1])[:90]
        path = out_dir / f"{safe}.pdf"
        if not path.exists():
            try:
                r = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0 electrocat-kb/0.1"})
                if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                    continue
                path.write_bytes(r.content)
                time.sleep(0.3)
            except Exception:
                continue
        sidecar = path.with_suffix(".json")
        sidecar.write_text(
            json.dumps({"doi": doi, "title": w.get("title"), "year": w.get("publication_year")}, ensure_ascii=False),
            encoding="utf-8",
        )
        saved.append({"doi": doi, "title": w.get("title"), "year": w.get("publication_year"), "path": str(path)})
        if len(saved) >= limit:
            break
    return saved
