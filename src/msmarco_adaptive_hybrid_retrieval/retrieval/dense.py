from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import faiss
import numpy as np
import torch

from msmarco_adaptive_hybrid_retrieval.models.bi_encoder import BiEncoder


@dataclass
class DenseRetrievalResult:
    ranked_pids: List[str]
    ranked_scores: List[float]
    latency_ms: float


class DenseIndexer:
    def __init__(self, normalize: bool = True):
        self.normalize = normalize
        self.pid_order: list[str] = []
        self.index: faiss.Index | None = None

    def build(
        self,
        encoder: BiEncoder,
        collection: Dict[str, str],
        device: torch.device,
        batch_size: int,
    ) -> None:
        self.pid_order = list(collection.keys())
        texts = [collection[pid] for pid in self.pid_order]
        emb = encoder.encode_texts(texts, device=device, batch_size=batch_size, show_progress=False)
        if emb.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")
        emb = emb.astype(np.float32)
        if self.normalize:
            faiss.normalize_L2(emb)
        dim = emb.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(emb)

    def save(self, index_path: str | Path, meta_path: str | Path) -> None:
        if self.index is None:
            raise RuntimeError("Dense index is not built.")
        ipath = Path(index_path)
        ipath.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(ipath))

        mpath = Path(meta_path)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with mpath.open("w", encoding="utf-8") as f:
            json.dump({"pid_order": self.pid_order, "normalize": self.normalize}, f)

    @classmethod
    def load(cls, index_path: str | Path, meta_path: str | Path) -> "DenseIndexer":
        with Path(meta_path).open("r", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(normalize=bool(meta.get("normalize", True)))
        obj.pid_order = list(meta["pid_order"])
        obj.index = faiss.read_index(str(index_path))
        return obj

    def retrieve(
        self,
        encoder: BiEncoder,
        query_text: str,
        device: torch.device,
        batch_size: int,
        topk: int,
    ) -> DenseRetrievalResult:
        if self.index is None:
            raise RuntimeError("Dense index is not loaded.")

        t0 = time.perf_counter()
        query_emb = encoder.encode_texts([query_text], device=device, batch_size=batch_size, show_progress=False)
        query_emb = query_emb.astype(np.float32)
        if self.normalize:
            faiss.normalize_L2(query_emb)
        scores, idx = self.index.search(query_emb, topk)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        indices = idx[0].tolist()
        vals = scores[0].tolist()
        pids = [self.pid_order[i] for i in indices if i >= 0]
        scrs = [float(v) for i, v in zip(indices, vals) if i >= 0]
        return DenseRetrievalResult(ranked_pids=pids, ranked_scores=scrs, latency_ms=latency_ms)

    def batch_retrieve(
        self,
        encoder: BiEncoder,
        queries: Dict[str, str],
        device: torch.device,
        batch_size: int,
        topk: int,
    ) -> Dict[str, DenseRetrievalResult]:
        out: Dict[str, DenseRetrievalResult] = {}
        for qid, qtext in queries.items():
            out[qid] = self.retrieve(encoder, qtext, device=device, batch_size=batch_size, topk=topk)
        return out


def as_score_dict(result: DenseRetrievalResult) -> Dict[str, float]:
    return {pid: score for pid, score in zip(result.ranked_pids, result.ranked_scores)}


def topk_from_scores(score_dict: Dict[str, float], topk: int) -> tuple[list[str], list[float]]:
    items = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)[:topk]
    return [k for k, _ in items], [float(v) for _, v in items]


def score_union_dict(*score_dicts: Sequence[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for d in score_dicts:
        out.update(d)
    return out
