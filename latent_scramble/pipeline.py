"""High-level scrambling pipeline: DP pass, adversarial pass, before/after report."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .candidates import MaskedLMCandidates, WordNetCandidates
from .detectors import DetectionResult, Detector
from .perturbers import AdversarialPerturber, CandidateFn, DPPerturber
from .semantic import SemanticGuard


@dataclass
class ScrambleReport:
    original: str
    scrambled: str
    edits: int
    semantic_similarity: float
    before: dict[str, DetectionResult]
    after: dict[str, DetectionResult]
    log: list[dict]


def _merge_candidates(*fns: CandidateFn) -> CandidateFn:
    def merged(text: str, s: int, e: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for fn in fns:
            for c in fn(text, s, e):
                k = c.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append(c)
        return out

    return merged


class Scrambler:
    """Compose a DP pass and an adversarial pass over input text."""

    def __init__(
        self,
        detectors: dict[str, Detector],
        semantic: SemanticGuard | None = None,
        candidate_source: str = "wordnet",
        mlm_model_id: str = "bert-base-uncased",
        device: str | None = None,
    ) -> None:
        if not detectors:
            raise ValueError("at least one detector is required")
        self.detectors = detectors
        self.semantic = semantic or SemanticGuard(device=device)

        if candidate_source == "wordnet":
            wn = WordNetCandidates()
            self.candidate_fn: CandidateFn = lambda t, s, e: wn.for_word(t[s:e])
        elif candidate_source == "mlm":
            mlm = MaskedLMCandidates(model_id=mlm_model_id, device=device)
            self.candidate_fn = lambda t, s, e: mlm.for_word_in_context(t, s, e)
        elif candidate_source == "both":
            wn = WordNetCandidates()
            mlm = MaskedLMCandidates(model_id=mlm_model_id, device=device)
            self.candidate_fn = _merge_candidates(
                lambda t, s, e: wn.for_word(t[s:e]),
                lambda t, s, e: mlm.for_word_in_context(t, s, e),
            )
        else:
            raise ValueError(f"unknown candidate source: {candidate_source}")

    def scramble(
        self,
        text: str,
        dp_epsilon: float | None = 1.0,
        dp_rate: float = 0.35,
        dp_min_similarity: float = 0.4,
        adversarial: bool = True,
        adversarial_detector: str | None = None,
        target_ai_prob: float = 0.3,
        max_adv_changes: int = 40,
        adv_min_similarity: float = 0.7,
        importance_samples: int | None = None,
        seed: int | None = None,
    ) -> ScrambleReport:
        before = {name: det.score(text) for name, det in self.detectors.items()}
        total_log: list[dict] = []
        edits = 0
        current = text

        if dp_epsilon is not None:
            dp = DPPerturber(
                self.candidate_fn,
                self.semantic,
                epsilon=dp_epsilon,
                substitution_rate=dp_rate,
                min_similarity=dp_min_similarity,
                seed=seed,
            )
            r = dp.perturb(current)
            current = r.text
            edits += r.edits
            for entry in r.log:
                entry["stage"] = "dp"
            total_log.extend(r.log)

        if adversarial:
            adv_name = adversarial_detector or next(iter(self.detectors))
            if adv_name not in self.detectors:
                raise ValueError(
                    f"adversarial_detector={adv_name!r} not in detectors {list(self.detectors)}"
                )
            adv = AdversarialPerturber(
                self.candidate_fn,
                self.detectors[adv_name],
                self.semantic,
                target_ai_prob=target_ai_prob,
                max_changes=max_adv_changes,
                min_similarity=adv_min_similarity,
                importance_samples=importance_samples,
                seed=seed,
            )
            r = adv.perturb(current)
            current = r.text
            edits += r.edits
            for entry in r.log:
                entry["stage"] = f"adv:{adv_name}"
            total_log.extend(r.log)

        after = {name: det.score(current) for name, det in self.detectors.items()}
        sim = self.semantic.cosine(text, current) if current != text else 1.0
        return ScrambleReport(
            original=text,
            scrambled=current,
            edits=edits,
            semantic_similarity=sim,
            before=before,
            after=after,
            log=total_log,
        )
