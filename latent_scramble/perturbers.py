"""Two perturbers: differentially-private substitution and adversarial substitution."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .base import Detector


_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z\-']*\b")


@dataclass
class Span:
    word: str
    start: int
    end: int


def find_word_spans(text: str) -> list[Span]:
    return [Span(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def replace_span(text: str, span: Span, new_word: str) -> str:
    if span.word and span.word[0].isupper():
        new_word = new_word[:1].upper() + new_word[1:]
    return text[: span.start] + new_word + text[span.end :]


@dataclass
class PerturbResult:
    text: str
    edits: int
    log: list[dict] = field(default_factory=list)


class _SemanticLike(Protocol):
    def cosine(self, a: str, b: str) -> float: ...


CandidateFn = Callable[[str, int, int], list[str]]


class DPPerturber:
    """Differentially-private token substitution via the exponential mechanism.

    For each chosen position, candidates are scored by semantic similarity to the
    original sentence (the utility function), then a substitution is sampled with
    probability proportional to exp(epsilon * utility / (2 * sensitivity)).

    Lower epsilon -> more noise -> stronger scrambling but lower faithfulness.
    """

    def __init__(
        self,
        candidate_fn: CandidateFn,
        semantic: _SemanticLike,
        epsilon: float = 1.0,
        substitution_rate: float = 0.35,
        sensitivity: float = 1.0,
        min_similarity: float = 0.4,
        seed: int | None = None,
    ) -> None:
        self.candidate_fn = candidate_fn
        self.semantic = semantic
        self.epsilon = epsilon
        self.rate = substitution_rate
        self.sensitivity = sensitivity
        self.min_similarity = min_similarity
        self.rng = random.Random(seed)

    def _sample(
        self, candidates: list[str], utilities: list[float]
    ) -> tuple[str, float]:
        weights = [
            math.exp(self.epsilon * u / (2.0 * self.sensitivity)) for u in utilities
        ]
        total = sum(weights)
        if total <= 0:
            return candidates[0], utilities[0]
        r = self.rng.random() * total
        cum = 0.0
        for c, w, u in zip(candidates, weights, utilities):
            cum += w
            if r <= cum:
                return c, u
        return candidates[-1], utilities[-1]

    def perturb(self, text: str, budget: int | None = None) -> PerturbResult:
        original_spans = find_word_spans(text)
        if not original_spans:
            return PerturbResult(text=text, edits=0)

        n_target = (
            budget if budget is not None else max(1, int(len(original_spans) * self.rate))
        )
        idxs = list(range(len(original_spans)))
        self.rng.shuffle(idxs)

        out = text
        edits = 0
        log: list[dict] = []

        for original_idx in idxs:
            if edits >= n_target:
                break
            spans_now = find_word_spans(out)
            if original_idx >= len(spans_now):
                continue
            span = spans_now[original_idx]
            raw = [
                c
                for c in self.candidate_fn(out, span.start, span.end)
                if c.lower() != span.word.lower()
            ]
            if not raw:
                continue
            scored: list[tuple[str, float]] = []
            for c in raw:
                alt = replace_span(out, span, c)
                sim = self.semantic.cosine(out, alt)
                if sim >= self.min_similarity:
                    scored.append((c, sim))
            if not scored:
                continue
            cs, us = zip(*scored)
            chosen, util = self._sample(list(cs), list(us))
            out = replace_span(out, span, chosen)
            edits += 1
            log.append(
                {
                    "position": original_idx,
                    "from": span.word,
                    "to": chosen,
                    "similarity": util,
                }
            )
        return PerturbResult(text=out, edits=edits, log=log)


class AdversarialPerturber:
    """Greedy adversarial substitution against a detector.

    Words are ranked by their importance to the detector (drop in AI probability
    when the word is masked). For each important word, candidate substitutions
    are scored by the detector; the substitution that reduces AI probability the
    most is accepted, subject to a semantic-similarity floor.
    """

    def __init__(
        self,
        candidate_fn: CandidateFn,
        detector: Detector,
        semantic: _SemanticLike,
        min_similarity: float = 0.7,
        max_changes: int = 40,
        target_ai_prob: float = 0.3,
        importance_samples: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.candidate_fn = candidate_fn
        self.detector = detector
        self.semantic = semantic
        self.min_similarity = min_similarity
        self.max_changes = max_changes
        self.target_ai_prob = target_ai_prob
        self.importance_samples = importance_samples
        self.rng = random.Random(seed)

    def _rank_by_importance(self, text: str) -> list[int]:
        spans = find_word_spans(text)
        if not spans:
            return []
        base = self.detector.score(text).ai_probability
        idxs = list(range(len(spans)))
        if self.importance_samples and self.importance_samples < len(idxs):
            idxs = self.rng.sample(idxs, self.importance_samples)
        scored: list[tuple[int, float]] = []
        for i in idxs:
            sp = spans[i]
            masked = text[: sp.start] + ("_" * len(sp.word)) + text[sp.end :]
            s = self.detector.score(masked).ai_probability
            scored.append((i, base - s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [i for i, delta in scored if delta > 0]

    def perturb(self, text: str) -> PerturbResult:
        out = text
        edits = 0
        log: list[dict] = []
        order = self._rank_by_importance(out)
        if not order:
            return PerturbResult(text=out, edits=0)

        for original_idx in order:
            if edits >= self.max_changes:
                break
            current_ai = self.detector.score(out).ai_probability
            if current_ai <= self.target_ai_prob:
                break
            spans_now = find_word_spans(out)
            if original_idx >= len(spans_now):
                continue
            sp = spans_now[original_idx]
            raw = [
                c
                for c in self.candidate_fn(out, sp.start, sp.end)
                if c.lower() != sp.word.lower()
            ]
            if not raw:
                continue

            best: tuple[str, str, float, float] | None = None
            for c in raw:
                alt = replace_span(out, sp, c)
                sim = self.semantic.cosine(out, alt)
                if sim < self.min_similarity:
                    continue
                p = self.detector.score(alt).ai_probability
                if best is None or p < best[2]:
                    best = (c, alt, p, sim)
            if best is None:
                continue
            cand, alt, p, sim = best
            if p < current_ai:
                out = alt
                edits += 1
                log.append(
                    {
                        "position": original_idx,
                        "from": sp.word,
                        "to": cand,
                        "ai_before": current_ai,
                        "ai_after": p,
                        "similarity": sim,
                    }
                )
        return PerturbResult(text=out, edits=edits, log=log)
