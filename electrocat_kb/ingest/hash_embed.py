from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable
from pathlib import Path

import numpy as np


def _tokens(text: str) -> list[str]:
    # Mixed Chinese bigrams + ASCII words; deterministic lightweight fallback.
    low = text.lower()
    out = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", low)
    bigrams = [low[i : i + 2] for i in range(len(low) - 1) if re.match(r"[\u4e00-\u9fff]{2}", low[i : i + 2])]
    return out + bigrams


def embed_text(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _tokens(text):
        h = int.from_bytes(hashlib.md5(tok.encode("utf-8")).digest()[:4], "big")
        idx = h % dim
        sign = 1.0 if (h >> 31) == 0 else -1.0
        vec[idx] += sign
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class Embedder:
    """Deterministic offline embedder: optional local multilingual ONNX, else hash.

    The backend and model are recorded in each chunk so a vector cannot silently
    mix embedding spaces. For research-grade semantic recall configure
    ELECTROCAT_EMBED_MODEL to a fastembed-supported local model.
    """
    def __init__(self, model_name: str | None = None, dim: int = 384) -> None:
        import os
        self.requested = model_name if model_name is not None else os.getenv("ELECTROCAT_EMBED_MODEL", "")
        self.dim = dim
        self.model = None
        self.backend = "hash"
        if self.requested:
            from fastembed import TextEmbedding
            self.model = TextEmbedding(model_name=self.requested, cache_dir=str(Path(__file__).resolve().parent.parent / "models"), local_files_only=True)
            self.backend = self.requested


    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.model is not None:
            return [v.tolist() for v in self.model.embed(texts)]
        return [embed_text(t, self.dim).tolist() for t in texts]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
