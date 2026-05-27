"""Smoke tests that exercise pure-logic paths without loading any neural models."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from latent_scramble.base import DetectionResult
from latent_scramble.perturbers import (
    AdversarialPerturber,
    DPPerturber,
    PerturbResult,
    find_word_spans,
    replace_span,
)


class FakeSemantic:
    def cosine(self, a: str, b: str) -> float:
        return 0.9 if a and b else 0.0


class FakeDetector:
    name = "fake"

    def __init__(self, base: float = 0.9, drop_per_call: float = 0.1) -> None:
        self.base = base
        self.drop = drop_per_call
        self.calls = 0

    def score(self, text: str) -> DetectionResult:
        p = max(0.0, self.base - self.drop * (self.calls // 4))
        self.calls += 1
        return DetectionResult(
            ai_probability=p, score=p, label="AI" if p > 0.5 else "Human"
        )


def test_find_word_spans_basic():
    spans = find_word_spans("Hello, world! It's fine.")
    assert [s.word for s in spans] == ["Hello", "world", "It's", "fine"]


def test_replace_span_preserves_initial_capital():
    text = "Hello world"
    spans = find_word_spans(text)
    assert replace_span(text, spans[0], "greetings") == "Greetings world"


def test_replace_span_lowercase_stays_lowercase():
    text = "hello world"
    spans = find_word_spans(text)
    assert replace_span(text, spans[1], "earth") == "hello earth"


def test_dp_perturber_makes_edits():
    text = "The quick brown fox jumps over the lazy dog"

    def cand(t: str, s: int, e: int) -> list[str]:
        return ["alpha", "beta", "gamma"]

    dp = DPPerturber(
        cand,
        FakeSemantic(),
        epsilon=2.0,
        substitution_rate=0.5,
        min_similarity=0.5,
        seed=42,
    )
    result = dp.perturb(text)
    assert isinstance(result, PerturbResult)
    assert result.edits >= 1
    assert result.text != text


def test_dp_perturber_respects_similarity_floor():
    text = "The quick brown fox"

    class StrictSemantic:
        def cosine(self, a: str, b: str) -> float:
            return 0.1

    def cand(t: str, s: int, e: int) -> list[str]:
        return ["zzz"]

    dp = DPPerturber(cand, StrictSemantic(), min_similarity=0.5, seed=0)
    result = dp.perturb(text)
    assert result.edits == 0
    assert result.text == text


def test_adversarial_perturber_runs_and_logs():
    text = "The model generates predictable patterns of text"

    def cand(t: str, s: int, e: int) -> list[str]:
        return ["alpha", "beta"]

    det = FakeDetector(base=0.9, drop_per_call=0.05)
    adv = AdversarialPerturber(
        cand,
        det,
        FakeSemantic(),
        min_similarity=0.5,
        max_changes=3,
        target_ai_prob=0.1,
        seed=0,
    )
    result = adv.perturb(text)
    assert isinstance(result, PerturbResult)
    assert isinstance(result.text, str) and len(result.text) > 0


def test_heuristic_detector_separates_ai_from_human():
    from latent_scramble.offline import HeuristicAIDetector

    det = HeuristicAIDetector()
    ai = (
        "The rapid development of artificial intelligence has led to numerous "
        "breakthroughs. Moreover, machine learning algorithms revolutionize "
        "industries. Furthermore, this facilitates seamless integration of "
        "robust solutions. Additionally, comprehensive ecosystems enhance "
        "productivity significantly."
    )
    human = (
        "I went to the store this morning and forgot my umbrella. Sky looked "
        "fine when I left, but halfway there the rain came down hard. I ducked "
        "into a cafe and ordered coffee while waiting it out. The barista joked "
        "about my drenched hoodie. By the time I made it home, my shopping list "
        "had turned to pulp in my pocket."
    )
    ai_score = det.score(ai)
    human_score = det.score(human)
    assert ai_score.ai_probability > human_score.ai_probability
    assert ai_score.label == "AI"
    assert human_score.label == "Human"


def test_adversarial_perturber_no_op_when_no_candidates():
    text = "alpha beta gamma"

    def cand(t: str, s: int, e: int) -> list[str]:
        return []

    det = FakeDetector(base=0.9)
    adv = AdversarialPerturber(cand, det, FakeSemantic(), seed=0)
    result = adv.perturb(text)
    assert result.edits == 0
    assert result.text == text


if __name__ == "__main__":
    import traceback

    failures = 0
    g = dict(globals())
    for name, fn in g.items():
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except Exception:
                failures += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
    raise SystemExit(failures)
