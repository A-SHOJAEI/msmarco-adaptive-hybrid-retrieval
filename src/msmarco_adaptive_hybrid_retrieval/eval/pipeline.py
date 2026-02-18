from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from msmarco_adaptive_hybrid_retrieval.data.msmarco import load_collection, load_qrels, load_queries
from msmarco_adaptive_hybrid_retrieval.eval.metrics import evaluate_rankings, p95_latency_ms, paired_bootstrap_test
from msmarco_adaptive_hybrid_retrieval.eval.reporting import render_report
from msmarco_adaptive_hybrid_retrieval.fusion.gate import QueryAdaptiveGate
from msmarco_adaptive_hybrid_retrieval.retrieval.bm25 import BM25Retriever, as_score_dict, merge_rankings
from msmarco_adaptive_hybrid_retrieval.retrieval.dense import DenseIndexer, as_score_dict as dense_score_dict
from msmarco_adaptive_hybrid_retrieval.training.pipeline import load_encoder_checkpoint
from msmarco_adaptive_hybrid_retrieval.utils.io import write_json
from msmarco_adaptive_hybrid_retrieval.utils.repro import resolve_device


def _load_gate(path: str | Path, device: torch.device) -> QueryAdaptiveGate:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = QueryAdaptiveGate(input_dim=int(payload["input_dim"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _predict_alphas(gate: QueryAdaptiveGate, query_emb: np.ndarray, device: torch.device) -> List[float]:
    q = torch.tensor(query_emb, dtype=torch.float32, device=device)
    out = gate(q).detach().cpu().numpy().astype(np.float64)
    return [float(x) for x in out.tolist()]


def _rankings_from_results(result_map: Dict[str, object]) -> Dict[str, List[str]]:
    return {qid: payload.ranked_pids for qid, payload in result_map.items()}


def evaluate_pipeline(config: dict) -> dict:
    data_root = Path(config["paths"]["data_root"])
    artifacts_root = Path(config["paths"]["artifacts_root"])

    with (data_root / "manifest.json").open("r", encoding="utf-8") as f:
        data_manifest = json.load(f)
    prepared = data_manifest["prepared"]

    with (artifacts_root / "train_summary.json").open("r", encoding="utf-8") as f:
        train_summary = json.load(f)

    collection = load_collection(prepared["collection_tsv"], max_passages=config["data"].get("max_passages"))
    queries_dev = load_queries(prepared["queries_dev_tsv"])
    qrels_dev = load_qrels(prepared["qrels_dev_tsv"])

    device = resolve_device(config["device"])
    topk = int(config["eval"]["topk"])

    bm25 = BM25Retriever.load(train_summary["bm25_index_path"])
    bm25_results = bm25.batch_retrieve(queries_dev, topk=topk)
    baseline_rankings = _rankings_from_results(bm25_results)
    baseline_metric = evaluate_rankings(baseline_rankings, qrels_dev)
    bm25_latency = [x.latency_ms for x in bm25_results.values()]

    main_meta = train_summary["variants"]["main"]
    nohard_meta = train_summary["variants"]["no_online_hard_negative"]

    main_encoder = load_encoder_checkpoint(main_meta["encoder_checkpoint"], device=device)
    nohard_encoder = load_encoder_checkpoint(nohard_meta["encoder_checkpoint"], device=device)

    main_dense = DenseIndexer.load(main_meta["dense_index"], main_meta["dense_meta"])
    nohard_dense = DenseIndexer.load(nohard_meta["dense_index"], nohard_meta["dense_meta"])

    main_dense_results = main_dense.batch_retrieve(
        main_encoder,
        queries_dev,
        device=device,
        batch_size=int(config["train"]["batch_size"]),
        topk=topk,
    )
    nohard_dense_results = nohard_dense.batch_retrieve(
        nohard_encoder,
        queries_dev,
        device=device,
        batch_size=int(config["train"]["batch_size"]),
        topk=topk,
    )

    main_dense_latency = [x.latency_ms for x in main_dense_results.values()]
    nohard_dense_latency = [x.latency_ms for x in nohard_dense_results.values()]

    main_gate = _load_gate(main_meta["gate_checkpoint"], device=device)
    nohard_gate = _load_gate(nohard_meta["gate_checkpoint"], device=device)

    qids = list(queries_dev.keys())
    qtxt = [queries_dev[qid] for qid in qids]

    t_gate0 = time.perf_counter()
    main_q_emb = main_encoder.encode_texts(qtxt, device=device, batch_size=int(config["train"]["batch_size"]))
    main_alpha = _predict_alphas(main_gate, main_q_emb, device=device)
    main_gate_latency_ms = ((time.perf_counter() - t_gate0) * 1000.0) / max(len(qids), 1)

    t_gate1 = time.perf_counter()
    nohard_q_emb = nohard_encoder.encode_texts(qtxt, device=device, batch_size=int(config["train"]["batch_size"]))
    nohard_alpha = _predict_alphas(nohard_gate, nohard_q_emb, device=device)
    nohard_gate_latency_ms = ((time.perf_counter() - t_gate1) * 1000.0) / max(len(qids), 1)

    main_rankings: Dict[str, List[str]] = {}
    nohard_rankings: Dict[str, List[str]] = {}
    fixed_alpha_rankings: Dict[str, List[str]] = {}
    dense_only_rankings: Dict[str, List[str]] = {}

    main_latency: List[float] = []
    nohard_latency: List[float] = []
    fixed_alpha_latency: List[float] = []

    for i, qid in enumerate(qids):
        bm25_scores = as_score_dict(bm25_results[qid])
        main_dense_scores = dense_score_dict(main_dense_results[qid])
        nohard_dense_scores = dense_score_dict(nohard_dense_results[qid])

        m_ranked, _ = merge_rankings(bm25_scores, main_dense_scores, alpha=main_alpha[i], topk=topk)
        n_ranked, _ = merge_rankings(bm25_scores, nohard_dense_scores, alpha=nohard_alpha[i], topk=topk)
        f_ranked, _ = merge_rankings(bm25_scores, main_dense_scores, alpha=0.5, topk=topk)
        d_ranked, _ = merge_rankings(bm25_scores={}, dense_scores=main_dense_scores, alpha=1.0, topk=topk)

        main_rankings[qid] = m_ranked
        nohard_rankings[qid] = n_ranked
        fixed_alpha_rankings[qid] = f_ranked
        dense_only_rankings[qid] = d_ranked

        main_latency.append(bm25_results[qid].latency_ms + main_dense_results[qid].latency_ms + main_gate_latency_ms)
        nohard_latency.append(bm25_results[qid].latency_ms + nohard_dense_results[qid].latency_ms + nohard_gate_latency_ms)
        fixed_alpha_latency.append(bm25_results[qid].latency_ms + main_dense_results[qid].latency_ms)

    main_metric = evaluate_rankings(main_rankings, qrels_dev)
    nohard_metric = evaluate_rankings(nohard_rankings, qrels_dev)
    fixed_metric = evaluate_rankings(fixed_alpha_rankings, qrels_dev)
    dense_only_metric = evaluate_rankings(dense_only_rankings, qrels_dev)

    baseline_mrr = baseline_metric.per_query_mrr_at_10
    n_resamples = int(config["eval"]["bootstrap_resamples"])
    bs_seed = int(config["eval"]["bootstrap_seed"])

    bm25_index_size = int(train_summary["bm25_index_size_bytes"])
    main_dense_size = int(main_meta["dense_index_size_bytes"])
    nohard_dense_size = int(nohard_meta["dense_index_size_bytes"])

    systems = {
        "baseline_bm25_only": {
            "description": "BM25-only first-stage retrieval (rank_bm25) over the passage corpus.",
            "metrics": {
                "MRR@10": baseline_metric.mrr_at_10,
                "Recall@100": baseline_metric.recall_at_100,
                "Recall@1000": baseline_metric.recall_at_1000,
                "nDCG@10": baseline_metric.ndcg_at_10,
                "P95_latency_ms": p95_latency_ms(bm25_latency),
                "index_size_bytes": bm25_index_size,
            },
        },
        "main_query_adaptive_fusion": {
            "description": "PyTorch bi-encoder with InfoNCE + online hard-negative mining and learned query-adaptive alpha(q) fusion of BM25 and dense scores.",
            "metrics": {
                "MRR@10": main_metric.mrr_at_10,
                "Recall@100": main_metric.recall_at_100,
                "Recall@1000": main_metric.recall_at_1000,
                "nDCG@10": main_metric.ndcg_at_10,
                "P95_latency_ms": p95_latency_ms(main_latency),
                "index_size_bytes": bm25_index_size + main_dense_size,
            },
            "paired_bootstrap_vs_baseline": paired_bootstrap_test(
                main_metric.per_query_mrr_at_10,
                baseline_mrr,
                n_resamples=n_resamples,
                seed=bs_seed,
            ),
        },
        "ablation_no_online_hard_negative_mining_random_negatives_only": {
            "description": "No online hard-negative mining (random negatives only).",
            "metrics": {
                "MRR@10": nohard_metric.mrr_at_10,
                "Recall@100": nohard_metric.recall_at_100,
                "Recall@1000": nohard_metric.recall_at_1000,
                "nDCG@10": nohard_metric.ndcg_at_10,
                "P95_latency_ms": p95_latency_ms(nohard_latency),
                "index_size_bytes": bm25_index_size + nohard_dense_size,
            },
            "paired_bootstrap_vs_baseline": paired_bootstrap_test(
                nohard_metric.per_query_mrr_at_10,
                baseline_mrr,
                n_resamples=n_resamples,
                seed=bs_seed,
            ),
        },
        "ablation_fixed_fusion_weight_alpha_0_5": {
            "description": "Fixed fusion weight (alpha=0.5) instead of learned query-adaptive alpha(q).",
            "metrics": {
                "MRR@10": fixed_metric.mrr_at_10,
                "Recall@100": fixed_metric.recall_at_100,
                "Recall@1000": fixed_metric.recall_at_1000,
                "nDCG@10": fixed_metric.ndcg_at_10,
                "P95_latency_ms": p95_latency_ms(fixed_alpha_latency),
                "index_size_bytes": bm25_index_size + main_dense_size,
            },
            "paired_bootstrap_vs_baseline": paired_bootstrap_test(
                fixed_metric.per_query_mrr_at_10,
                baseline_mrr,
                n_resamples=n_resamples,
                seed=bs_seed,
            ),
        },
        "ablation_dense_only_no_lexical_fusion": {
            "description": "Dense-only retrieval (no lexical fusion).",
            "metrics": {
                "MRR@10": dense_only_metric.mrr_at_10,
                "Recall@100": dense_only_metric.recall_at_100,
                "Recall@1000": dense_only_metric.recall_at_1000,
                "nDCG@10": dense_only_metric.ndcg_at_10,
                "P95_latency_ms": p95_latency_ms(main_dense_latency),
                "index_size_bytes": main_dense_size,
            },
            "paired_bootstrap_vs_baseline": paired_bootstrap_test(
                dense_only_metric.per_query_mrr_at_10,
                baseline_mrr,
                n_resamples=n_resamples,
                seed=bs_seed,
            ),
        },
    }

    results = {
        "run_name": config["run_name"],
        "seed": int(config["seed"]),
        "deterministic": bool(config["deterministic"]),
        "config_path": config["_meta"]["config_path"],
        "systems": systems,
    }

    results_path = artifacts_root / "results.json"
    report_path = artifacts_root / "report.md"

    write_json(results, results_path)
    report_path.write_text(render_report(results), encoding="utf-8")

    return results
