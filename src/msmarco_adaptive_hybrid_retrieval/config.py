from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "run_name": "adaptive_hybrid_retrieval",
    "seed": 42,
    "deterministic": True,
    "device": "auto",
    "paths": {
        "data_root": "data",
        "artifacts_root": "artifacts",
    },
    "data": {
        "mode": "real",
        "triples_subset_rows": 20_000_000,
        "max_passages": None,
        "urls": {
            "collection_tar": "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz",
            "queries_tar": "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz",
            "qrels_train": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv",
            "qrels_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv",
            "triples": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qidpidtriples.train.full.2.tsv.gz",
        },
        "checksums": {},
    },
    "model": {
        "backbone": "bert-base-uncased",
        "max_length": 64,
        "normalize_embeddings": True,
    },
    "train": {
        "batch_size": 16,
        "epochs": 2,
        "lr": 2e-5,
        "weight_decay": 0.01,
        "temperature": 0.05,
        "mixed_precision": False,
        "grad_accum_steps": 1,
        "hard_negative_refresh_every": 1,
        "hard_negative_topk": 10,
        "train_gate": {
            "enabled": True,
            "epochs": 5,
            "lr": 1e-3,
            "candidate_topk": 100,
        },
    },
    "bm25": {
        "backend": "rank_bm25",
        "k1": 0.82,
        "b": 0.68,
    },
    "eval": {
        "topk": 1000,
        "bootstrap_resamples": 10_000,
        "bootstrap_seed": 123,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        user_cfg = yaml.safe_load(f) or {}

    config = _deep_merge(DEFAULT_CONFIG, user_cfg)

    data_root = Path(config["paths"]["data_root"])
    artifacts_root = Path(config["paths"]["artifacts_root"])
    data_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    config["_meta"] = {
        "config_path": str(path.resolve()),
        "loaded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return config


def save_run_config(config: Dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
