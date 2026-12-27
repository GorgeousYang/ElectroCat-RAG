"""Lazy, fail-soft local ONNX dense vector & cross-encoder reranker backend.

- Uses mmap_mode='r' for vectors_fp16.npy so cold start takes milliseconds.
- Loads ONLY local files from electrocat_kb/models/ (no runtime downloads).
- Gracefully degrades to BM25 FTS5 if fastembed/onnxruntime is unavailable.
"""
from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class VectorIndex:
    _instance_lock = threading.Lock()
    _instances: dict[str, "VectorIndex"] = {}

    @classmethod
    def get(cls, package_root: str | Path, config: dict[str, Any] | None = None) -> "VectorIndex":
        key = str(Path(package_root).resolve())
        with cls._instance_lock:
            inst = cls._instances.get(key)
            if inst is None:
                inst = cls(Path(package_root), config or {})
                cls._instances[key] = inst
            return inst

    def __init__(self, package_root: Path, config: dict[str, Any]) -> None:
        self.package_root = package_root.resolve()
        self.models_dir = self.package_root / "models"
        self.vec_path = self.package_root / "data" / "vectors_fp16.npy"
        self.meta_path = self.package_root / "data" / "vector_meta.json"
        self.embed_model_name = (config.get("embed") or {}).get("model", "BAAI/bge-small-en-v1.5")
        self.rerank_model_name = (config.get("rerank") or {}).get("model", "")
        self.rerank_apply_sigmoid = bool((config.get("rerank") or {}).get("apply_sigmoid", True))
        self.degraded_reason: str = ""
        self.last_error: str = ""

        self._lock = threading.Lock()
        self._vectors_loaded = False
        self._matrix: np.ndarray | None = None
        self._meta: dict[str, Any] | None = None
        self._chunk_ids: list[str] = []
        self._doc_types: np.ndarray | None = None
        self._is_si: np.ndarray | None = None
        self._is_preprint: np.ndarray | None = None
        self._has_dft: np.ndarray | None = None
        self._doc_id_list: list[str] = []

        self._embedder = None
        self._embedder_tried = False
        self._reranker = None
        self._reranker_tried = False

    def _ensure_vectors(self) -> bool:
        if self._vectors_loaded:
            return self._matrix is not None
        with self._lock:
            if self._vectors_loaded:
                return self._matrix is not None
            self._vectors_loaded = True
            if not self.vec_path.is_file() or not self.meta_path.is_file():
                self.degraded_reason = "vector index files missing"
                return False
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                mat = np.load(str(self.vec_path), mmap_mode="r")
                chunk_ids = meta.get("chunk_ids") or []
                if mat.shape[0] != len(chunk_ids):
                    self.degraded_reason = "vector matrix / metadata length mismatch"
                    return False
                self._meta = meta
                self._matrix = mat
                self._chunk_ids = chunk_ids
                self._doc_id_list = meta.get("doc_ids") or []
                self._doc_types = np.asarray(meta.get("doc_types") or [""] * len(chunk_ids))
                self._is_si = np.asarray(meta.get("is_si") or [0] * len(chunk_ids), dtype=np.uint8)
                self._is_preprint = np.asarray(meta.get("is_preprint") or [0] * len(chunk_ids), dtype=np.uint8)
                self._has_dft = np.asarray(meta.get("has_dft") or [0] * len(chunk_ids), dtype=np.uint8)
                return True
            except Exception as exc:
                self.degraded_reason = f"vector load failed: {type(exc).__name__}: {exc}"
                return False

    def _ensure_embedder(self) -> bool:
        if self._embedder_tried:
            return self._embedder is not None
        with self._lock:
            if self._embedder_tried:
                return self._embedder is not None
            self._embedder_tried = True
            try:
                from fastembed import TextEmbedding

                self._embedder = TextEmbedding(
                    model_name=self.embed_model_name,
                    cache_dir=str(self.models_dir),
                    local_files_only=True,
                    threads=min(8, os.cpu_count() or 4),
                )
                return True
            except Exception as exc:
                self.degraded_reason = f"fastembed embedder unavailable: {type(exc).__name__}: {exc}"
                self._embedder = None
                return False

    def _ensure_reranker(self) -> bool:
        if self._reranker_tried:
            return self._reranker is not None
        with self._lock:
            if self._reranker_tried:
                return self._reranker is not None
            self._reranker_tried = True
            if not self.rerank_model_name:
                return False
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._reranker = TextCrossEncoder(
                    model_name=self.rerank_model_name,
                    cache_dir=str(self.models_dir),
                    local_files_only=True,
                    threads=min(8, os.cpu_count() or 4),
                )
                return True
            except Exception as exc:
                self.degraded_reason = (self.degraded_reason + "; " if self.degraded_reason else "") + (
                    f"reranker unavailable: {type(exc).__name__}: {exc}"
                )
                self._reranker = None
                return False

    @property
    def dense_available(self) -> bool:
        return self._ensure_vectors() and self._ensure_embedder()

    @property
    def rerank_available(self) -> bool:
        return self._ensure_reranker()

    def health(self) -> dict[str, Any]:
        return {
            "dense_available": bool(self.dense_available),
            "rerank_available": bool(self.rerank_available),
            "embed_model": self.embed_model_name,
            "rerank_model": self.rerank_model_name,
            "n_vectors": int(self._matrix.shape[0]) if self._matrix is not None else 0,
            "degraded_reason": self.degraded_reason,
            "last_error": self.last_error,
        }

    def search(
        self,
        queries: list[str],
        top_k: int = 40,
        *,
        doc_types: set[str] | None = None,
        include_si: bool = True,
        include_preprints: bool = True,
        only_computational: bool = False,
        doc_id_filter: str | None = None,
        is_si_filter: bool | None = None,
    ) -> list[tuple[str, float]]:
        if not queries or not self._ensure_vectors() or not self._ensure_embedder():
            return []
        mat = self._matrix
        assert mat is not None
        n = mat.shape[0]
        if n == 0:
            return []

        # Build filter mask once
        mask = np.ones(n, dtype=bool)
        if doc_types is not None and self._doc_types is not None:
            if not doc_types:
                return []
            mask &= np.isin(self._doc_types, list(doc_types))
        if is_si_filter is True and self._is_si is not None:
            mask &= self._is_si == 1
        elif is_si_filter is False and self._is_si is not None:
            mask &= self._is_si == 0
        elif not include_si and self._is_si is not None:
            mask &= self._is_si == 0
        if not include_preprints and self._is_preprint is not None:
            mask &= self._is_preprint == 0
        if only_computational and self._has_dft is not None and self._doc_types is not None:
            mask &= (self._has_dft == 1) & (self._doc_types == "paper")
        if doc_id_filter:
            did_low = doc_id_filter.lower()
            mask &= np.asarray([d.lower() == did_low for d in self._doc_id_list], dtype=bool)

        if not mask.any():
            return []

        # Embed queries and take max cosine score per chunk across query variants
        try:
            qvecs = []
            for v in self._embedder.embed(queries):
                arr = np.asarray(v, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 0:
                    arr /= norm
                qvecs.append(arr)
            if not qvecs:
                return []
            qmat = np.vstack(qvecs).T  # (dim, Q)
        except Exception as exc:
            self.last_error = f"embed runtime failed: {type(exc).__name__}: {exc}"
            return []

        # Slice dot products to keep peak RAM low (~48 MB)
        best_scores = np.full(n, -2.0, dtype=np.float32)
        step = 32768
        for start in range(0, n, step):
            end = min(n, start + step)
            sub_mask = mask[start:end]
            if not sub_mask.any():
                continue
            block = np.asarray(mat[start:end], dtype=np.float32)
            dots = block @ qmat  # (block, Q)
            s = dots.max(axis=1)
            s = np.where(sub_mask, s, -2.0)
            best_scores[start:end] = s

        k = min(top_k, int(mask.sum()))
        if k <= 0:
            return []
        idx = np.argpartition(best_scores, -k)[-k:]
        idx = idx[np.argsort(-best_scores[idx])]
        return [(self._chunk_ids[int(i)], float(best_scores[int(i)])) for i in idx if best_scores[int(i)] > -1.5]

    def rerank(self, query: str, texts: list[str]) -> list[float] | None:
        if not texts or not self._ensure_reranker():
            return None
        assert self._reranker is not None
        try:
            raw = [float(s) for s in self._reranker.rerank(query, texts)]
        except Exception as exc:
            self.last_error = f"rerank runtime failed: {type(exc).__name__}: {exc}"
            return None
        if self.rerank_apply_sigmoid:
            return [_sigmoid(s) for s in raw]
        return raw
