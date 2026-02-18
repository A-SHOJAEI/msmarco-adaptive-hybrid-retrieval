from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass
class MetricBundle:
    mrr_at_10: float
    recall_at_100: float
    recall_at_1000: float
    ndcg_at_10: float
    per_query_mrr_at_10: Dict[str, float]


def _dcg(relevances: Sequence[int]) -> float:
    out = 0.0
    for i, rel in enumerate(relevances, start=1):
        if rel <= 0:
            continue
        out += rel / np.log2(i + 1)
    return float(out)


def evaluate_rankings(
    rankings: Dict[str, List[str]],
    qrels: Dict[str, set[str]],
) -> MetricBundle:
    mrr_list = []
    recall100_list = []
    recall1000_list = []
    ndcg10_list = []
    per_q_mrr: Dict[str, float] = {}

    qids = sorted(qrels.keys())
    for qid in qids:
        relevant = qrels[qid]
        ranked = rankings.get(qid, [])

        mrr = 0.0
        for idx, pid in enumerate(ranked[:10], start=1):
            if pid in relevant:
                mrr = 1.0 / idx
                break
        per_q_mrr[qid] = mrr
        mrr_list.append(mrr)

        rel_100 = sum(1 for pid in ranked[:100] if pid in relevant)
        rel_1000 = sum(1 for pid in ranked[:1000] if pid in relevant)

        recall100_list.append(rel_100 / max(len(relevant), 1))
        recall1000_list.append(rel_1000 / max(len(relevant), 1))

        gains = [1 if pid in relevant else 0 for pid in ranked[:10]]
        ideal = [1] * min(len(relevant), 10)
        ndcg = 0.0
        idcg = _dcg(ideal)
        if idcg > 0:
            ndcg = _dcg(gains) / idcg
        ndcg10_list.append(ndcg)

    return MetricBundle(
        mrr_at_10=float(np.mean(mrr_list) if mrr_list else 0.0),
        recall_at_100=float(np.mean(recall100_list) if recall100_list else 0.0),
        recall_at_1000=float(np.mean(recall1000_list) if recall1000_list else 0.0),
        ndcg_at_10=float(np.mean(ndcg10_list) if ndcg10_list else 0.0),
        per_query_mrr_at_10=per_q_mrr,
    )


def p95_latency_ms(latencies_ms: Sequence[float]) -> float:
    if not latencies_ms:
        return 0.0
    return float(np.percentile(np.asarray(latencies_ms, dtype=np.float32), 95))


def paired_bootstrap_test(
    system_scores: Dict[str, float],
    baseline_scores: Dict[str, float],
    n_resamples: int,
    seed: int,
) -> Dict[str, float]:
    qids = sorted(set(system_scores.keys()) & set(baseline_scores.keys()))
    if not qids:
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_value_two_sided": 1.0,
            "n_queries": 0,
            "n_resamples": n_resamples,
        }

    rng = np.random.default_rng(seed)
    sys_arr = np.asarray([system_scores[qid] for qid in qids], dtype=np.float64)
    base_arr = np.asarray([baseline_scores[qid] for qid in qids], dtype=np.float64)

    diffs = []
    n = len(qids)
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diff = sys_arr[idx].mean() - base_arr[idx].mean()
        diffs.append(diff)

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    observed = float(sys_arr.mean() - base_arr.mean())
    p_left = float(np.mean(diffs_arr <= 0.0))
    p_right = float(np.mean(diffs_arr >= 0.0))
    p_value = min(1.0, 2.0 * min(p_left, p_right))

    return {
        "mean_diff": observed,
        "ci95_low": float(np.percentile(diffs_arr, 2.5)),
        "ci95_high": float(np.percentile(diffs_arr, 97.5)),
        "p_value_two_sided": p_value,
        "n_queries": n,
        "n_resamples": n_resamples,
    }
