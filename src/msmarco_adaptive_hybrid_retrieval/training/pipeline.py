from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch

from msmarco_adaptive_hybrid_retrieval.data.msmarco import (
    load_collection,
    load_qrels,
    load_queries,
    load_triples,
)
from msmarco_adaptive_hybrid_retrieval.fusion.gate import (
    GateTrainingExample,
    QueryAdaptiveGate,
    train_query_adaptive_gate,
)
from msmarco_adaptive_hybrid_retrieval.models.bi_encoder import BiEncoder, info_nce_loss
from msmarco_adaptive_hybrid_retrieval.retrieval.bm25 import BM25Retriever, as_score_dict
from msmarco_adaptive_hybrid_retrieval.retrieval.dense import DenseIndexer, as_score_dict as dense_score_dict
from msmarco_adaptive_hybrid_retrieval.utils.io import chunks, file_size_bytes, write_json
from msmarco_adaptive_hybrid_retrieval.utils.repro import resolve_device, set_seed

LOGGER = logging.getLogger(__name__)


def _prepare_training_maps(
    triples: List[Tuple[str, str, str]],
    qrels_train: Dict[str, set[str]],
) -> tuple[Dict[str, str], Dict[str, str]]:
    qid_to_pos: Dict[str, str] = {}
    qid_to_neg: Dict[str, str] = {}

    for qid, pos, neg in triples:
        if qid not in qid_to_pos:
            qid_to_pos[qid] = pos
        if qid not in qid_to_neg:
            qid_to_neg[qid] = neg

    for qid, pids in qrels_train.items():
        if qid not in qid_to_pos and pids:
            qid_to_pos[qid] = sorted(pids)[0]

    return qid_to_pos, qid_to_neg


def _mine_hard_negatives(
    model: BiEncoder,
    queries_train: Dict[str, str],
    collection: Dict[str, str],
    qrels_train: Dict[str, set[str]],
    batch_size: int,
    topk: int,
    device: torch.device,
) -> Dict[str, str]:
    qid_order = list(queries_train.keys())
    pid_order = list(collection.keys())

    passage_emb = model.encode_texts([collection[pid] for pid in pid_order], device=device, batch_size=batch_size, show_progress=False)
    query_emb = model.encode_texts([queries_train[qid] for qid in qid_order], device=device, batch_size=batch_size, show_progress=False)

    passage_emb = passage_emb.astype(np.float32)
    query_emb = query_emb.astype(np.float32)
    faiss.normalize_L2(passage_emb)
    faiss.normalize_L2(query_emb)

    index = faiss.IndexFlatIP(passage_emb.shape[1])
    index.add(passage_emb)

    k = max(topk, 5)
    scores, idx = index.search(query_emb, k)
    _ = scores

    hard_negatives: Dict[str, str] = {}
    all_pids = set(pid_order)
    for qi, qid in enumerate(qid_order):
        positives = qrels_train.get(qid, set())
        picked = None
        for j in idx[qi].tolist():
            if j < 0:
                continue
            pid = pid_order[j]
            if pid not in positives:
                picked = pid
                break
        if picked is None:
            fallback = sorted(all_pids - positives)
            if fallback:
                picked = fallback[0]
        if picked is not None:
            hard_negatives[qid] = picked

    return hard_negatives


def _build_epoch_rows(
    qid_to_pos: Dict[str, str],
    qid_to_neg_default: Dict[str, str],
    override_hard_negs: Dict[str, str],
    queries_train: Dict[str, str],
    collection: Dict[str, str],
) -> List[Tuple[str, str, str]]:
    rows: List[Tuple[str, str, str]] = []
    for qid, qtxt in queries_train.items():
        pos_pid = qid_to_pos.get(qid)
        neg_pid = override_hard_negs.get(qid, qid_to_neg_default.get(qid))
        if pos_pid is None or neg_pid is None:
            continue
        if pos_pid not in collection or neg_pid not in collection:
            continue
        rows.append((qtxt, collection[pos_pid], collection[neg_pid]))
    return rows


def _train_single_variant(
    variant_name: str,
    model: BiEncoder,
    config: dict,
    queries_train: Dict[str, str],
    collection: Dict[str, str],
    qrels_train: Dict[str, set[str]],
    qid_to_pos: Dict[str, str],
    qid_to_neg_default: Dict[str, str],
    use_hard_negatives: bool,
    device: torch.device,
) -> dict:
    train_cfg = config["train"]
    seed = int(config["seed"])
    set_seed(seed, deterministic=bool(config["deterministic"]))

    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=bool(train_cfg["mixed_precision"]) and device.type == "cuda")

    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    grad_accum_steps = int(train_cfg["grad_accum_steps"])
    refresh_every = int(train_cfg["hard_negative_refresh_every"])
    hard_topk = int(train_cfg["hard_negative_topk"])

    history = []
    hard_negs: Dict[str, str] = {}

    for epoch in range(epochs):
        if use_hard_negatives and (epoch % refresh_every == 0):
            LOGGER.info("[%s] refreshing hard negatives at epoch %s", variant_name, epoch)
            hard_negs = _mine_hard_negatives(
                model,
                queries_train,
                collection,
                qrels_train,
                batch_size=batch_size,
                topk=hard_topk,
                device=device,
            )

        rows = _build_epoch_rows(
            qid_to_pos,
            qid_to_neg_default,
            hard_negs if use_hard_negatives else {},
            queries_train,
            collection,
        )

        local_rng = random.Random(seed + epoch)
        local_rng.shuffle(rows)

        if not rows:
            LOGGER.warning("[%s] no rows available for training.", variant_name)
            break

        t0 = time.perf_counter()
        running_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch_rows in enumerate(chunks(rows, batch_size), start=1):
            qtxt = [x[0] for x in batch_rows]
            postxt = [x[1] for x in batch_rows]
            negtxt = [x[2] for x in batch_rows]

            with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                q_emb = model(qtxt, device=device)
                p_emb = model(postxt, device=device)
                n_emb = model(negtxt, device=device)
                loss = info_nce_loss(
                    q_emb,
                    p_emb,
                    n_emb,
                    temperature=float(train_cfg["temperature"]),
                )
                loss = loss / grad_accum_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % grad_accum_steps == 0:
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item() * grad_accum_steps)
            n_steps += 1

        if n_steps % grad_accum_steps != 0:
            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        epoch_time_s = time.perf_counter() - t0
        epoch_loss = running_loss / max(n_steps, 1)
        history.append({"epoch": epoch + 1, "loss": epoch_loss, "time_s": epoch_time_s})
        LOGGER.info("[%s] epoch=%s loss=%.6f time=%.2fs", variant_name, epoch + 1, epoch_loss, epoch_time_s)

    return {
        "variant": variant_name,
        "history": history,
    }


def _save_encoder_checkpoint(model: BiEncoder, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model.model_name,
        "max_length": model.max_length,
        "normalize_embeddings": model.normalize_embeddings,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)


def load_encoder_checkpoint(path: str | Path, device: torch.device) -> BiEncoder:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = BiEncoder(
        model_name=payload["model_name"],
        max_length=int(payload["max_length"]),
        normalize_embeddings=bool(payload["normalize_embeddings"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model


def _train_gate_for_variant(
    model: BiEncoder,
    bm25: BM25Retriever,
    dense_index: DenseIndexer,
    queries_train: Dict[str, str],
    qrels_train: Dict[str, set[str]],
    config: dict,
    device: torch.device,
) -> tuple[QueryAdaptiveGate, dict]:
    gate_cfg = config["train"]["train_gate"]
    gate_enabled = bool(gate_cfg.get("enabled", True))
    candidate_topk = int(gate_cfg["candidate_topk"])

    bm25_results = bm25.batch_retrieve(queries_train, topk=candidate_topk)
    dense_results = dense_index.batch_retrieve(
        model,
        queries_train,
        device=device,
        batch_size=int(config["train"]["batch_size"]),
        topk=candidate_topk,
    )

    qids = list(queries_train.keys())
    q_emb = model.encode_texts([queries_train[qid] for qid in qids], device=device, batch_size=int(config["train"]["batch_size"]))

    examples: List[GateTrainingExample] = []
    for i, qid in enumerate(qids):
        positives = qrels_train.get(qid, set())
        if not positives:
            continue
        examples.append(
            GateTrainingExample(
                qid=qid,
                query_emb=q_emb[i],
                bm25_scores=as_score_dict(bm25_results[qid]),
                dense_scores=dense_score_dict(dense_results[qid]),
                positive_pids=positives,
            )
        )

    gate = QueryAdaptiveGate(input_dim=q_emb.shape[1])
    if gate_enabled:
        gate = train_query_adaptive_gate(
            gate,
            examples,
            epochs=int(gate_cfg["epochs"]),
            lr=float(gate_cfg["lr"]),
            device=device,
        )
    else:
        with torch.no_grad():
            gate.proj.weight.zero_()
            gate.proj.bias.zero_()

    gate_meta = {
        "enabled": gate_enabled,
        "n_examples": len(examples),
        "input_dim": int(q_emb.shape[1]),
        "epochs": int(gate_cfg["epochs"]),
        "lr": float(gate_cfg["lr"]),
        "candidate_topk": candidate_topk,
    }
    return gate, gate_meta


def train_pipeline(config: dict) -> dict:
    data_root = Path(config["paths"]["data_root"])
    artifacts_root = Path(config["paths"]["artifacts_root"])
    manifest_path = data_root / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError("Data manifest missing. Run data step first.")

    with manifest_path.open("r", encoding="utf-8") as f:
        data_manifest = json.load(f)
    prepared = data_manifest["prepared"]

    collection = load_collection(prepared["collection_tsv"], max_passages=config["data"].get("max_passages"))
    queries_train = load_queries(prepared["queries_train_tsv"])
    qrels_train = load_qrels(prepared["qrels_train_tsv"])
    triples = load_triples(prepared["triples_subset_tsv"])

    qid_to_pos, qid_to_neg_default = _prepare_training_maps(triples, qrels_train)

    device = resolve_device(config["device"])

    bm25 = BM25Retriever(k1=float(config["bm25"]["k1"]), b=float(config["bm25"]["b"]))
    bm25.fit(collection)

    retr_dir = artifacts_root / "retrieval"
    retr_dir.mkdir(parents=True, exist_ok=True)
    bm25_path = retr_dir / "bm25_index.pkl"
    bm25.save(bm25_path)

    variants = [
        ("main", True),
        ("no_online_hard_negative", False),
    ]

    train_summary = {
        "device": str(device),
        "collection_size": len(collection),
        "train_query_count": len(queries_train),
        "variants": {},
        "bm25_index_path": str(bm25_path),
        "bm25_index_size_bytes": file_size_bytes(bm25_path),
    }

    for variant_name, use_hard in variants:
        LOGGER.info("Training variant: %s", variant_name)
        model = BiEncoder(
            model_name=config["model"]["backbone"],
            max_length=int(config["model"]["max_length"]),
            normalize_embeddings=bool(config["model"]["normalize_embeddings"]),
        )

        variant_history = _train_single_variant(
            variant_name=variant_name,
            model=model,
            config=config,
            queries_train=queries_train,
            collection=collection,
            qrels_train=qrels_train,
            qid_to_pos=qid_to_pos,
            qid_to_neg_default=qid_to_neg_default,
            use_hard_negatives=use_hard,
            device=device,
        )

        variant_dir = artifacts_root / "models" / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = variant_dir / "encoder.pt"
        _save_encoder_checkpoint(model, ckpt_path)

        dense = DenseIndexer(normalize=True)
        dense.build(model, collection=collection, device=device, batch_size=int(config["train"]["batch_size"]))
        dense_index_path = variant_dir / "dense.faiss"
        dense_meta_path = variant_dir / "dense_meta.json"
        dense.save(dense_index_path, dense_meta_path)

        gate, gate_meta = _train_gate_for_variant(
            model,
            bm25,
            dense,
            queries_train,
            qrels_train,
            config,
            device,
        )
        gate_path = variant_dir / "fusion_gate.pt"
        torch.save({"state_dict": gate.state_dict(), **gate_meta}, gate_path)

        train_summary["variants"][variant_name] = {
            **variant_history,
            "use_online_hard_negatives": use_hard,
            "encoder_checkpoint": str(ckpt_path),
            "dense_index": str(dense_index_path),
            "dense_meta": str(dense_meta_path),
            "dense_index_size_bytes": file_size_bytes(dense_index_path) + file_size_bytes(dense_meta_path),
            "gate_checkpoint": str(gate_path),
            "gate_meta": gate_meta,
        }

    write_json(train_summary, artifacts_root / "train_summary.json")
    return train_summary
