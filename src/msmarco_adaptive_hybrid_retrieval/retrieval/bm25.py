from __future__ import annotations

import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi


TOKEN_PATTERN = re.compile(r"\w+")


def default_tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class RetrievalResult:
    ranked_pids: List[str]
    ranked_scores: List[float]
    latency_ms: float


class BM25Retriever:
    def __init__(self, k1: float = 0.82, b: float = 0.68):
        self.k1 = float(k1)
        self.b = float(b)
        self.pid_order: List[str] = []
        self.corpus_tokens: List[List[str]] = []
        self.model: BM25Okapi | None = None

    def fit(self, collection: Dict[str, str]) -> None:
        self.pid_order = list(collection.keys())
        self.corpus_tokens = [default_tokenize(collection[pid]) for pid in self.pid_order]
        self.model = BM25Okapi(self.corpus_tokens, k1=self.k1, b=self.b)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "pid_order": self.pid_order,
            "corpus_tokens": self.corpus_tokens,
        }
        with out.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Retriever":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        obj = cls(k1=payload["k1"], b=payload["b"])
        obj.pid_order = payload["pid_order"]
        obj.corpus_tokens = payload["corpus_tokens"]
        obj.model = BM25Okapi(obj.corpus_tokens, k1=obj.k1, b=obj.b)
        return obj

    def retrieve(self, query_text: str, topk: int = 1000) -> RetrievalResult:
        if self.model is None:
            raise RuntimeError("BM25 index is not built.")
        qtokens = default_tokenize(query_text)
        t0 = time.perf_counter()
        scores = self.model.get_scores(qtokens)
        top_idx = np.argsort(scores)[::-1][:topk]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pids = [self.pid_order[i] for i in top_idx]
        vals = [float(scores[i]) for i in top_idx]
        return RetrievalResult(ranked_pids=pids, ranked_scores=vals, latency_ms=latency_ms)

    def batch_retrieve(self, queries: Dict[str, str], topk: int = 1000) -> Dict[str, RetrievalResult]:
        out: Dict[str, RetrievalResult] = {}
        for qid, query_text in queries.items():
            out[qid] = self.retrieve(query_text, topk=topk)
        return out


def min_max_normalize(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    arr = np.asarray(scores, dtype=np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    if mx - mn < 1e-12:
        return [0.0 for _ in scores]
    return ((arr - mn) / (mx - mn)).tolist()


def as_score_dict(result: RetrievalResult) -> Dict[str, float]:
    return {pid: score for pid, score in zip(result.ranked_pids, result.ranked_scores)}


def merge_rankings(
    bm25_scores: Dict[str, float],
    dense_scores: Dict[str, float],
    alpha: float,
    topk: int,
) -> Tuple[List[str], List[float]]:
    all_pids = list(set(bm25_scores.keys()) | set(dense_scores.keys()))

    bm_vals = [bm25_scores.get(pid, 0.0) for pid in all_pids]
    de_vals = [dense_scores.get(pid, 0.0) for pid in all_pids]

    bm_norm = min_max_normalize(bm_vals)
    de_norm = min_max_normalize(de_vals)

    fused = [alpha * d + (1.0 - alpha) * b for b, d in zip(bm_norm, de_norm)]
    order = np.argsort(np.asarray(fused))[::-1][:topk]

    ranked_pids = [all_pids[i] for i in order]
    ranked_scores = [float(fused[i]) for i in order]
    return ranked_pids, ranked_scores
