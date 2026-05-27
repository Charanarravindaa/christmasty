"""Sentence-embedding similarity guard used to constrain perturbations."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class SemanticGuard:
    """Mean-pooled MiniLM embeddings + cosine similarity.

    Uses a sentence-transformer-style encoder via the bare HF model so we don't
    pull in the sentence-transformers dependency.
    """

    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def embed(self, texts: list[str]) -> torch.Tensor:
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to(self.device)
        out = self.model(**enc).last_hidden_state
        mask = enc.attention_mask.unsqueeze(-1).to(out.dtype)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(pooled, dim=-1)

    def cosine(self, a: str, b: str) -> float:
        e = self.embed([a, b])
        return float((e[0] * e[1]).sum())
