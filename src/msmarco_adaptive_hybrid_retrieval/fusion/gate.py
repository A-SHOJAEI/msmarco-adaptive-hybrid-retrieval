from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn

from msmarco_adaptive_hybrid_retrieval.retrieval.bm25 import min_max_normalize


class QueryAdaptiveGate(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, 1)

    def forward(self, query_emb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(query_emb)).squeeze(-1)


@dataclass
class GateTrainingExample:
    qid: str
    query_emb: np.ndarray
    bm25_scores: Dict[str, float]
    dense_scores: Dict[str, float]
    positive_pids: set[str]


def _build_fused_scores(
    alpha: torch.Tensor,
    bm25_scores: Dict[str, float],
    dense_scores: Dict[str, float],
) -> Tuple[list[str], torch.Tensor]:
    pids = list(set(bm25_scores.keys()) | set(dense_scores.keys()))
    if not pids:
        return [], torch.zeros(0, dtype=torch.float32, device=alpha.device)

    bm = [bm25_scores.get(pid, 0.0) for pid in pids]
    de = [dense_scores.get(pid, 0.0) for pid in pids]
    bm_norm = torch.tensor(min_max_normalize(bm), dtype=torch.float32, device=alpha.device)
    de_norm = torch.tensor(min_max_normalize(de), dtype=torch.float32, device=alpha.device)
    fused = alpha * de_norm + (1.0 - alpha) * bm_norm
    return pids, fused


def train_query_adaptive_gate(
    model: QueryAdaptiveGate,
    examples: Iterable[GateTrainingExample],
    epochs: int,
    lr: float,
    device: torch.device,
) -> QueryAdaptiveGate:
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    example_list = list(examples)
    if not example_list:
        return model

    for _ in range(epochs):
        optimizer.zero_grad()
        losses = []
        for ex in example_list:
            q_emb = torch.tensor(ex.query_emb, dtype=torch.float32, device=device).unsqueeze(0)
            alpha = model(q_emb)[0]
            pids, fused = _build_fused_scores(alpha, ex.bm25_scores, ex.dense_scores)
            if len(pids) < 2:
                continue

            pos_idx = [i for i, pid in enumerate(pids) if pid in ex.positive_pids]
            neg_idx = [i for i, pid in enumerate(pids) if pid not in ex.positive_pids]
            if not pos_idx or not neg_idx:
                continue

            pos_scores = fused[pos_idx]
            neg_scores = fused[neg_idx]
            pairwise = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
            loss = -torch.log(torch.sigmoid(pairwise) + 1e-8).mean()
            losses.append(loss)

        if not losses:
            continue

        batch_loss = torch.stack(losses).mean()
        batch_loss.backward()
        optimizer.step()

    return model


@torch.no_grad()
def predict_alpha(model: QueryAdaptiveGate, query_emb: np.ndarray, device: torch.device) -> float:
    model.eval()
    q = torch.tensor(query_emb, dtype=torch.float32, device=device).unsqueeze(0)
    alpha = model(q).item()
    return float(alpha)
