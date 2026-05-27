"""Offline detector and semantic guard for environments without HF access.

These let the pipeline run end-to-end with only NLTK + scikit-learn — useful
for CI, sandboxed evaluation, and quick reproductions when the HF Hub is
unreachable.
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Iterable

from .base import DetectionResult


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z\-']*\b")


# Words/phrasings consistently overused in AI prose (from detection literature
# and observed ChatGPT/GPT-4 outputs).
AI_TELL_WORDS: frozenset[str] = frozenset({
    "delve", "tapestry", "showcase", "showcases", "navigate", "navigating",
    "comprehensive", "moreover", "furthermore", "however", "thus", "therefore",
    "intricate", "intricately", "facilitate", "facilitates", "leverage",
    "leverages", "robust", "underscore", "underscores", "encompass",
    "encompasses", "endeavor", "paramount", "myriad", "realm", "harness",
    "harnessing", "pivotal", "crucial", "essential", "significantly",
    "substantial", "substantially", "rapid", "rapidly", "remarkable",
    "remarkably", "numerous", "various", "diverse", "multifaceted",
    "holistic", "synergy", "ecosystem", "landscape", "paradigm",
    "transformative", "innovative", "groundbreaking", "revolutionize",
    "revolutionary", "unprecedented", "seamless", "seamlessly", "streamline",
    "streamlined", "optimize", "optimized", "enhance", "enhanced",
    "additionally", "consequently", "specifically", "notably", "indeed",
    "essentially", "fundamentally",
})


# Reference statistics computed from the first 5000 sentences of the
# NLTK Brown corpus. Override via HeuristicAIDetector(human_stats=...) if you
# want to calibrate against a different reference.
BROWN_BASELINE: dict[str, float] = {
    "sentence_length_cv": 0.564,
    "tell_density": 0.00152,
    "ttr": 0.137,
}


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(text) if p.strip()]
    return parts or [text]


def _words(text: str) -> list[str]:
    return [m.group(0) for m in _WORD_RE.finditer(text)]


def _log_ratio(a: float, b: float, floor: float = 5e-5) -> float:
    return math.log((a + floor) / (b + floor))


def compute_baseline_from_corpus(sentences: Iterable[Iterable[str]]) -> dict[str, float]:
    """Compute reference (human) statistics from a tokenized corpus.

    Each element of `sentences` is an iterable of word tokens.
    """
    sents = [list(s) for s in sentences]
    sent_lens = [len(s) for s in sents if s]
    if len(sent_lens) < 2:
        raise ValueError("need at least 2 sentences to compute baseline")
    cv = statistics.stdev(sent_lens) / statistics.mean(sent_lens)
    tokens = [w.lower() for s in sents for w in s if _WORD_RE.match(w)]
    if not tokens:
        raise ValueError("corpus produced zero word tokens")
    tells = sum(1 for t in tokens if t in AI_TELL_WORDS)
    return {
        "sentence_length_cv": cv,
        "tell_density": tells / len(tokens),
        "ttr": len(set(tokens)) / len(tokens),
    }


class HeuristicAIDetector:
    """Multi-feature heuristic AI detector with no neural-model dependency.

    Signals (each compared to a human reference, then combined via a clipped
    logistic):
      - AI-tell word density (frequency of words common in AI prose)
      - Sentence-length coefficient of variation (low CV = uniform = AI-like)
      - Type-token-ratio deviation from the reference

    Calibrated against NLTK Brown by default. Pass `human_stats=` to override.
    """

    name = "heuristic-ai-detector"

    def __init__(
        self,
        human_stats: dict[str, float] | None = None,
        tell_words: Iterable[str] | None = None,
        tell_weight: float = 0.9,
        burst_weight: float = 0.7,
        ttr_weight: float = 0.5,
        bias: float = -1.5,
        clip: float = 8.0,
    ) -> None:
        self.human_stats = dict(human_stats or BROWN_BASELINE)
        self.tell_words = frozenset(tell_words) if tell_words is not None else AI_TELL_WORDS
        self.tell_weight = tell_weight
        self.burst_weight = burst_weight
        self.ttr_weight = ttr_weight
        self.bias = bias
        self.clip = clip

    def score(self, text: str) -> DetectionResult:
        sents = _split_sentences(text)
        sent_lens = [len(_words(s)) for s in sents]
        sent_lens = [n for n in sent_lens if n > 0]
        words = [w.lower() for w in _words(text)]
        if not words or not sent_lens:
            return DetectionResult(0.5, 0.0, "Human")

        tells = sum(1 for w in words if w in self.tell_words)
        tell_density = tells / len(words)
        if len(sent_lens) >= 2 and statistics.mean(sent_lens) > 0:
            sent_cv = statistics.stdev(sent_lens) / statistics.mean(sent_lens)
        else:
            sent_cv = self.human_stats["sentence_length_cv"]
        ttr = len(set(words)) / len(words)

        tell_signal = _log_ratio(tell_density, self.human_stats["tell_density"])
        burst_signal = _log_ratio(self.human_stats["sentence_length_cv"], sent_cv)
        ttr_signal = -abs(ttr - self.human_stats["ttr"]) / max(
            self.human_stats["ttr"], 1e-4
        )

        z = (
            self.tell_weight * tell_signal
            + self.burst_weight * burst_signal
            + self.ttr_weight * ttr_signal
            + self.bias
        )
        z = max(-self.clip, min(self.clip, z))
        ai_p = 1.0 / (1.0 + math.exp(-z))
        return DetectionResult(
            ai_probability=ai_p,
            score=ai_p,
            label="AI" if ai_p > 0.5 else "Human",
            extras={
                "tell_density": tell_density,
                "sent_cv": sent_cv,
                "ttr": ttr,
                "tell_count": tells,
                "n_words": len(words),
            },
        )


class TFIDFSemantic:
    """TF-IDF (unigram+bigram) cosine similarity as a stand-in semantic guard.

    Stricter than sentence-transformer similarity — closer to lexical overlap —
    so use lower thresholds (e.g. min_similarity around 0.3-0.4 for DP and
    0.3-0.5 for adversarial) than the MiniLM-based guard.
    """

    def __init__(
        self,
        corpus: list[str],
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int = 20000,
        min_df: int = 2,
    ) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            lowercase=True,
            sublinear_tf=True,
        )
        self._vec.fit(corpus)

    def cosine(self, a: str, b: str) -> float:
        from sklearn.metrics.pairwise import cosine_similarity

        m = self._vec.transform([a, b])
        return float(cosine_similarity(m[0], m[1])[0, 0])
