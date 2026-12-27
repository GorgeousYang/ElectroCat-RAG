from __future__ import annotations


def gate(results: list[dict], tau_high: float = 0.45, tau_low: float = 0.18) -> dict:
    if not results:
        return {"confidence": "none", "results": [], "note": "未检索到可靠依据"}
    best = results[0].get("rerank_score", 0.0)
    # rerank_score in this lightweight fallback is overlap-based 0..1
    if best >= tau_high:
        return {"confidence": "high", "results": results}
    if best >= tau_low:
        return {"confidence": "low", "results": results, "note": "检索置信度低，建议核对原文"}
    return {"confidence": "none", "results": [], "note": "未检索到可靠依据"}
