from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from ..ingest.hash_embed import cosine, embed_text


def _tokens(text: str) -> list[str]:
    low = text.lower()
    words = re.findall(r"[a-z0-9_]+", low)
    zh = re.findall(r"[\u4e00-\u9fff]", low)
    bigrams = [low[i:i + 2] for i in range(len(low) - 1) if re.match(r"[\u4e00-\u9fff]{2}", low[i:i + 2])]
    return words + zh + bigrams


class BM25Index:
    """In-memory inverted index over the current candidate set (one query)."""

    def __init__(self, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(chunks)
        self.docs: list[Counter[str]] = [
            Counter(
                _tokens(
                    " ".join(
                        filter(
                            None,
                            [
                                c.get("search_text"),
                                c["text"],
                                c.get("summary", ""),
                                " ".join(c.get("keywords", [])),
                            ],
                        )
                    )
                )
            )
            for c in chunks
        ]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(1, self.n)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(self.docs):
            for term, freq in d.items():
                self.postings.setdefault(term, []).append((i, freq))

    def scores(self, query: str, ids: list[str]) -> dict[str, float]:
        q_toks = set(_tokens(query))
        result: dict[str, float] = {}
        for term in q_toks:
            posting = self.postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for i, freq in posting:
                dl = max(1, self.lengths[i])
                value = idf * (freq * (self.k1 + 1)) / (
                    freq + self.k1 * (1 - self.b + self.b * dl / max(1, self.avgdl))
                )
                cid = ids[i]
                result[cid] = result.get(cid, 0.0) + value
        return result


def _bm25_scores(query: str, chunks: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    if not chunks:
        return {}
    return BM25Index(chunks, k1, b).scores(query, [c["id"] for c in chunks])


def hybrid_retrieve(chunks: list[dict[str, Any]], queries: list[str], vec_top: int = 30,
                    bm25_top: int = 30, rrf_k: int = 60,
                    embedder: Any = None,
                    lexical_ranked: dict[str, list[tuple[str, float]]] | None = None) -> list[dict[str, Any]]:
    vec_acc: dict[str, float] = {}
    # Must produce vectors in the same space as the indexed chunks. The query
    # backend is never silently mixed with a different model's embedding.
    qvectors = embedder.embed(queries) if embedder is not None else [embed_text(q) for q in queries]
    qbackend = getattr(embedder, "backend", "hash") if embedder is not None else "hash"
    bm25_acc: dict[str, float] = {}
    ids = [c["id"] for c in chunks]
    # The optional on-disk lexical index returns the exact original BM25
    # scores. Retain magnitudes because they decide the ordering across query
    # variants before reciprocal-rank fusion.
    bm25 = BM25Index(chunks) if lexical_ranked is None else None
    for q, qvec in zip(queries, qvectors):
        qv = np.asarray(qvec, dtype=np.float32)
        eligible = [(c["id"], c["embedding"]) for c in chunks
                    if c.get("embedding_backend", "hash") == qbackend and len(c["embedding"]) == len(qv)]
        if eligible:
            ids, matrix = zip(*eligible)
            mat = np.vstack(matrix)
            denom = np.linalg.norm(mat, axis=1) * max(float(np.linalg.norm(qv)), 1e-12)
            vals = (mat @ qv) / np.maximum(denom, 1e-12)
            v_scores = dict(zip(ids, vals.tolist()))
        else:
            v_scores = {}
        for cid, sc in sorted(v_scores.items(), key=lambda x: -x[1])[:vec_top]:
            vec_acc[cid] = max(vec_acc.get(cid, 0.0), sc)
        if bm25 is not None:
            b_scores = bm25.scores(q, ids)
            ranked_lexical = sorted(b_scores.items(), key=lambda x: -x[1])[:bm25_top]
        else:
            ranked_lexical = (lexical_ranked or {}).get(q, [])[:bm25_top]
        for cid, sc in ranked_lexical:
            bm25_acc[cid] = max(bm25_acc.get(cid, 0.0), sc)
    # RRF over rank positions
    fused: dict[str, float] = {}
    # One ranked list per source (vector, BM25), not per query variant: using
    # a dict keyed by chunk ID across variants silently kept only the best
    # score in each list and could drop the exact passage for an identifier.
    for acc in (vec_acc, bm25_acc):
        ranked = sorted(acc.items(), key=lambda x: -x[1])
        for rank, (cid, _) in enumerate(ranked, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    by_id = {c["id"]: c for c in chunks}
    out = []
    for cid, score in sorted(fused.items(), key=lambda x: -x[1]):
        if cid in by_id:
            c = dict(by_id[cid])
            c["score"] = score
            out.append(c)
    return out


def simple_rerank(query: str, candidates: list[dict[str, Any]], top: int = 8,
                  variants: list[str] | None = None) -> list[dict[str, Any]]:
    qsets = [set(_tokens(v)) for v in (variants or [query])]
    qsets = [s for s in qsets if s]
    scored = []
    for c in candidates:
        text = (c.get("text", "") + " " + " ".join(c.get("questions", [])) + " " + " ".join(c.get("keywords", []))).lower()
        # Substring matching makes short element symbols dangerous: `au`
        # appears inside "because" and `i` almost everywhere. Match lexical
        # tokens for ASCII words/numbers; retain substring only for Chinese
        # characters and bigrams where there are no whitespace boundaries.
        text_tokens = set(_tokens(text))
        best = 0.0
        for q_set in qsets:
            total_w = 0.0
            hit_w = 0.0
            # English variants should not be diluted by Chinese character tokens
            ascii_only = all(ord(ch) < 128 for ch in " ".join(q_set))
            for t in q_set:
                if not ascii_only and t not in ("x",) and not re.match(r"[a-z0-9_]+", t) and any(ch.isdigit() or ch.isupper() for ch in t):
                    pass
                # Exact identifiers/numbers (Au(110), Sn(112), PBE, CO2, 400) carry more weight
                if t in {"i", "k", "na", "li", "cs", "rb", "cl", "br", "f", "h", "o", "c", "n", "eau", "e"}:
                    w = 3.0
                elif any(ch.isdigit() for ch in t) or (len(t) >= 2 and any(ch.isupper() for ch in t)):
                    w = 3.0
                elif re.match(r"[a-z]{2,}", t):
                    w = 2.0
                else:
                    w = 0.05
                total_w += w
                ascii_term = bool(re.fullmatch(r"[a-z0-9_]+", t))
                matched = (t in text_tokens) if ascii_term else (t in text)
                if matched:
                    hit_w += w
            best = max(best, hit_w / max(1e-9, total_w))
        # lexical overlap is bounded to 0..1; keep RRF tiny so tau thresholds remain meaningful
        score = best + 0.05 * float(c.get("score", 0.0))
        # Software/how-to questions should reach the appropriate documentation
        # above an incidental mention in a paper. This is still text retrieval.
        lowq = query.lower()
        software_intent = re.search(
            r"vmd|mdanalysis|vaspkit|materials\s*studio|vesta|gaussian|potcar|kpoints|incar|"
            r"怎么|如何|教程|使用|操作|分析步骤|安装|how to|tutorial|manual", lowq,
        )
        if software_intent and c.get("doc_type") in {"manual", "tutorial"}:
            score += 0.22
            # Prefer an exact named software match over a generic tutorial.
            named = re.findall(r"mdanalysis|vmd|vaspkit|materials\s*studio|vesta|gaussian", lowq)
            if any(name in text for name in named):
                score += 0.18
        # Parameter-intent boosts: method passages containing concrete parameter patterns rank first.
        lowq = query.lower()
        # PDF text frequently wraps a phrase over a line break. Normalising
        # whitespace lets parameter patterns see the continuous sentence.
        lowtext = re.sub(r"\s+", " ", c.get("text", "").lower())
        if re.search(r"截断能|cutoff|cut-off|cut off", lowq):
            if re.search(r"cut[\s-]?off.{0,120}\d{2,4}\s*ev|\d{2,4}\s*ev.{0,80}cut[\s-]?off", lowtext):
                score += 0.40
        if re.search(r"泛函|functional", lowq) and re.search(r"\b(pbe|pbe0|b3lyp|rpbe|hse06|scan)\b", lowtext):
            score += 0.15
        if re.search(r"氢键|hydrogen bond", lowq) and re.search(r"hydrogen bond", lowtext):
            score += 0.15
        # For an anion named by its element, require that ion in the passage
        # (or an explicit halide/hydration term). Merely saying "anion" can
        # match carbonate, hydroxide or any other electrolyte species.
        ion_names = {
            "i": r"\biodide\b|\bi[−-]|\bi ion\b",
            "碘": r"\biodide\b|\bi[−-]|\bi ion\b",
            "cl": r"\bchloride\b|\bcl[−-]|\bcl ion\b",
            "氯": r"\bchloride\b|\bcl[−-]|\bcl ion\b",
            "br": r"\bbromide\b|\bbr[−-]|\bbr ion\b",
            "溴": r"\bbromide\b|\bbr[−-]|\bbr ion\b",
            "f": r"\bfluoride\b|\bf[−-]|\bf ion\b",
            "氟": r"\bfluoride\b|\bf[−-]|\bf ion\b",
        }
        named: list[str] = []
        if re.search(r"阴离子|anion", lowq) and not re.search(r"阳离子", lowq):
            named = [pattern for token, pattern in ion_names.items()
                     if re.search(rf"(?<![A-Za-z]){re.escape(token)}(?![A-Za-z])", lowq)]
            if named and not any(re.search(pattern, lowtext) for pattern in named):
                score -= 0.28
        # A passage that names the specific reaction and ion together is more
        # informative than a generic anion review. This is a bounded intent
        # match and does not assert the direction or size of the effect.
        if named and any(re.search(pattern, lowtext) for pattern in named):
            if re.search(r"CO2|CO₂", lowq) and re.search(r"CO2|CO₂", lowtext):
                score += 0.06
            if re.search(r"吸附|adsorp", lowq) and re.search(r"adsorb", lowtext):
                score += 0.06
            if re.search(r"偶联|偶合|coupling|dimer", lowq) and re.search(
                r"coupl|dimer|OCCO|CO[–—-]CO", lowtext
            ):
                score += 0.08
        # General method/parameter intent: favour passages that actually contain
        # numerical settings or method details. This is a bounded rank hint, not
        # claim that every number answers the question.
        if re.search(r"截断能|cutoff|cut-off|cut off|method|methods|方法|参数|模拟|设置|计算方式", lowq):
            if re.search(r"\b(?:computational|simulation|calculation)s?\s+(?:details?|methods?|setup)|\b(?:we|were|was|is)\s+(?:performed|carried out|set|used)\b", lowtext):
                score += 0.12
            if re.search(r"\b\d+(?:\.\d+)?\s*(?:eV|Ry|K|fs|ps|Å|kV|V)\b", c.get("text", "")):
                score += 0.08
        item = dict(c)
        item["rerank_score"] = score
        scored.append(item)
    scored.sort(key=lambda x: -x["rerank_score"])
    return scored[:top]
