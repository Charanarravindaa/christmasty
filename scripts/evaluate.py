"""Quick evaluation harness: scramble a passage and print before/after detector scores."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from latent_scramble.detectors import PerplexityDetector, RobertaDetector
from latent_scramble.pipeline import Scrambler


SAMPLE = (
    "The rapid development of artificial intelligence has led to numerous breakthroughs "
    "in recent years. Researchers have made significant progress in natural language "
    "processing, computer vision, and reinforcement learning. These advances have enabled "
    "new applications across many industries, including healthcare, finance, and education. "
    "However, important questions remain about safety, alignment, and the societal impact "
    "of these technologies."
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default=None, help="Override the built-in sample text")
    parser.add_argument("--text-file", default=None, help="Read input text from a file")
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--no-dp", action="store_true")
    parser.add_argument("--no-adversarial", action="store_true")
    parser.add_argument("--candidates", default="wordnet", choices=["wordnet", "mlm", "both"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.text:
        text = args.text
    elif args.text_file:
        with open(args.text_file) as f:
            text = f.read()
    else:
        text = SAMPLE

    detectors = {
        "roberta": RobertaDetector(device=args.device),
        "perplexity": PerplexityDetector(device=args.device),
    }
    scrambler = Scrambler(
        detectors=detectors,
        candidate_source=args.candidates,
        device=args.device,
    )
    report = scrambler.scramble(
        text,
        dp_epsilon=None if args.no_dp else args.epsilon,
        adversarial=not args.no_adversarial,
        seed=args.seed,
    )

    print("=== ORIGINAL ===")
    print(report.original)
    print()
    print("=== SCRAMBLED ===")
    print(report.scrambled)
    print()
    print(f"edits: {report.edits}    semantic_sim: {report.semantic_similarity:.3f}")
    for name in detectors:
        b, a = report.before[name], report.after[name]
        print(
            f"[{name:11s}] AI-prob {b.ai_probability:.3f} ({b.label})"
            f"  ->  {a.ai_probability:.3f} ({a.label})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
