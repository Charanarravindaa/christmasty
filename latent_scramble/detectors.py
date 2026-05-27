"""AI-content detectors with a uniform scoring interface."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import DetectionResult, Detector

__all__ = ["DetectionResult", "Detector", "RobertaDetector", "PerplexityDetector"]


class RobertaDetector:
    """OpenAI's RoBERTa-based GPT-2 output detector."""

    name = "roberta-openai-detector"

    def __init__(
        self,
        model_id: str = "openai-community/roberta-base-openai-detector",
        device: str | None = None,
    ) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model_id)
            .to(self.device)
            .eval()
        )
        # The released checkpoint labels: 0 = Real (human), 1 = Fake (AI).
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        ai_idx = None
        for idx, label in id2label.items():
            if label.lower() in {"fake", "ai", "label_1"}:
                ai_idx = idx
                break
        self._ai_idx = ai_idx if ai_idx is not None else 1

    @torch.no_grad()
    def score(self, text: str) -> DetectionResult:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)
        logits = self.model(**inputs).logits[0]
        probs = F.softmax(logits, dim=-1)
        ai_p = float(probs[self._ai_idx])
        return DetectionResult(
            ai_probability=ai_p,
            score=ai_p,
            label="AI" if ai_p > 0.5 else "Human",
        )


class PerplexityDetector:
    """Heuristic detector: low perplexity and low burstiness suggest AI text.

    Combines mean per-token NLL ("perplexity") and the standard deviation of
    per-token NLL ("burstiness") into a sigmoid-mapped AI probability.
    """

    name = "perplexity-burstiness"

    def __init__(
        self,
        model_id: str = "gpt2",
        device: str | None = None,
        ai_ppl_threshold: float = 40.0,
        ppl_weight: float = 2.0,
        burst_weight: float = 0.8,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device).eval()
        self.ai_ppl_threshold = ai_ppl_threshold
        self.ppl_weight = ppl_weight
        self.burst_weight = burst_weight

    @torch.no_grad()
    def _token_nll(self, text: str) -> torch.Tensor:
        enc = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=1024
        ).to(self.device)
        ids = enc.input_ids[0]
        if ids.numel() < 2:
            return torch.empty(0)
        logits = self.model(input_ids=ids.unsqueeze(0)).logits[0]
        shift_logits = logits[:-1]
        shift_labels = ids[1:]
        nll = F.cross_entropy(shift_logits, shift_labels, reduction="none")
        return nll.detach().cpu()

    def score(self, text: str) -> DetectionResult:
        nll = self._token_nll(text)
        if nll.numel() == 0:
            return DetectionResult(ai_probability=0.5, score=0.0, label="Human")
        ppl = float(torch.exp(nll.mean()))
        burstiness = float(nll.std()) if nll.numel() > 1 else 0.0
        ppl_signal = (self.ai_ppl_threshold - ppl) / max(self.ai_ppl_threshold, 1e-6)
        bursty_signal = 1.0 - burstiness
        z = self.ppl_weight * ppl_signal + self.burst_weight * bursty_signal
        ai_p = float(torch.sigmoid(torch.tensor(z)))
        return DetectionResult(
            ai_probability=ai_p,
            score=ai_p,
            label="AI" if ai_p > 0.5 else "Human",
            extras={"perplexity": ppl, "burstiness": burstiness},
        )
