from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


@dataclass
class EncoderBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class BiEncoder(nn.Module):
    def __init__(self, model_name: str, max_length: int = 64, normalize_embeddings: bool = True):
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.normalize_embeddings = normalize_embeddings
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.backbone = AutoModel.from_pretrained(model_name)

    def _tokenize(self, texts: List[str], device: torch.device) -> EncoderBatch:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return EncoderBatch(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )

    def forward(self, texts: List[str], device: torch.device) -> torch.Tensor:
        tok = self._tokenize(texts, device)
        out = self.backbone(input_ids=tok.input_ids, attention_mask=tok.attention_mask)
        token_embeddings = out.last_hidden_state
        mask = tok.attention_mask.unsqueeze(-1).to(token_embeddings.dtype)
        pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        if self.normalize_embeddings:
            pooled = F.normalize(pooled, p=2, dim=1)
        return pooled

    @torch.no_grad()
    def encode_texts(
        self,
        texts: Iterable[str],
        device: torch.device,
        batch_size: int,
        show_progress: bool = False,
    ) -> np.ndarray:
        self.eval()
        buffer: list[str] = []
        out_chunks: list[np.ndarray] = []

        iterator = texts
        if show_progress:
            iterator = tqdm(iterator, desc="encode", leave=False)

        for text in iterator:
            buffer.append(text)
            if len(buffer) >= batch_size:
                emb = self.forward(buffer, device=device)
                out_chunks.append(emb.detach().cpu().numpy())
                buffer = []

        if buffer:
            emb = self.forward(buffer, device=device)
            out_chunks.append(emb.detach().cpu().numpy())

        if not out_chunks:
            return np.zeros((0, self.backbone.config.hidden_size), dtype=np.float32)
        return np.concatenate(out_chunks, axis=0).astype(np.float32)


def info_nce_loss(query_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    docs = torch.cat([pos_emb, neg_emb], dim=0)
    logits = query_emb @ docs.T
    logits = logits / temperature
    labels = torch.arange(query_emb.size(0), device=query_emb.device)
    return F.cross_entropy(logits, labels)
