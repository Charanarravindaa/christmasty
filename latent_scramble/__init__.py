"""Lazy re-exports so importing the package doesn't pull torch until needed."""
from __future__ import annotations

from .base import DetectionResult, Detector

__all__ = [
    "DetectionResult",
    "Detector",
    "Scrambler",
    "ScrambleReport",
    "RobertaDetector",
    "PerplexityDetector",
    "DPPerturber",
    "AdversarialPerturber",
    "PerturbResult",
    "find_word_spans",
    "replace_span",
    "SemanticGuard",
    "WordNetCandidates",
    "MaskedLMCandidates",
    "HeuristicAIDetector",
    "TFIDFSemantic",
]


_LAZY: dict[str, tuple[str, str]] = {
    "Scrambler": (".pipeline", "Scrambler"),
    "ScrambleReport": (".pipeline", "ScrambleReport"),
    "RobertaDetector": (".detectors", "RobertaDetector"),
    "PerplexityDetector": (".detectors", "PerplexityDetector"),
    "DPPerturber": (".perturbers", "DPPerturber"),
    "AdversarialPerturber": (".perturbers", "AdversarialPerturber"),
    "PerturbResult": (".perturbers", "PerturbResult"),
    "find_word_spans": (".perturbers", "find_word_spans"),
    "replace_span": (".perturbers", "replace_span"),
    "SemanticGuard": (".semantic", "SemanticGuard"),
    "WordNetCandidates": (".candidates", "WordNetCandidates"),
    "MaskedLMCandidates": (".candidates", "MaskedLMCandidates"),
    "HeuristicAIDetector": (".offline", "HeuristicAIDetector"),
    "TFIDFSemantic": (".offline", "TFIDFSemantic"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(mod_name, package=__name__)
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
