"""CLI entrypoint: scramble text from stdin/file and print a before/after report."""
from __future__ import annotations

import argparse
import json
import sys

from .detectors import PerplexityDetector, RobertaDetector
from .pipeline import Scrambler


def _build_detectors(which: str, adv_detector: str, skip_adv: bool, device: str | None):
    needed: set[str] = set()
    if which in ("roberta", "both"):
        needed.add("roberta")
    if which in ("perplexity", "both"):
        needed.add("perplexity")
    if not skip_adv:
        needed.add(adv_detector)

    detectors = {}
    for name in needed:
        if name == "roberta":
            detectors[name] = RobertaDetector(device=device)
        elif name == "perplexity":
            detectors[name] = PerplexityDetector(device=device)
    return detectors


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="scramble",
        description="Scramble AI-generated text via differential privacy and adversarial substitution.",
    )
    p.add_argument("--input", "-i", help="Input file path (default: stdin)")
    p.add_argument("--output", "-o", help="Output file for scrambled text (default: stdout)")
    p.add_argument("--report", help="Optional JSON report path")
    p.add_argument("--epsilon", type=float, default=1.0, help="DP epsilon (lower = more noise)")
    p.add_argument("--no-dp", action="store_true", help="Skip the DP pass")
    p.add_argument("--dp-rate", type=float, default=0.35, help="Fraction of words considered in DP pass")
    p.add_argument("--dp-min-sim", type=float, default=0.4, help="DP semantic-similarity floor")
    p.add_argument("--no-adversarial", action="store_true", help="Skip the adversarial pass")
    p.add_argument("--target-ai-prob", type=float, default=0.3, help="Adversarial target AI probability")
    p.add_argument("--max-adv-changes", type=int, default=40, help="Max adversarial substitutions")
    p.add_argument("--adv-min-sim", type=float, default=0.7, help="Adversarial semantic-similarity floor")
    p.add_argument("--importance-samples", type=int, default=None, help="Subsample words for adversarial importance ranking")
    p.add_argument("--candidates", choices=["wordnet", "mlm", "both"], default="wordnet")
    p.add_argument("--detectors", choices=["roberta", "perplexity", "both"], default="both")
    p.add_argument("--adv-detector", choices=["roberta", "perplexity"], default="roberta",
                   help="Detector to attack adversarially")
    p.add_argument("--device", default=None, help="cuda / cpu / mps (default: auto)")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    text = (open(args.input).read() if args.input else sys.stdin.read()).strip()
    if not text:
        print("error: empty input", file=sys.stderr)
        return 2

    detectors = _build_detectors(
        args.detectors, args.adv_detector, args.no_adversarial, args.device
    )
    scrambler = Scrambler(
        detectors=detectors,
        candidate_source=args.candidates,
        device=args.device,
    )
    report = scrambler.scramble(
        text=text,
        dp_epsilon=None if args.no_dp else args.epsilon,
        dp_rate=args.dp_rate,
        dp_min_similarity=args.dp_min_sim,
        adversarial=not args.no_adversarial,
        adversarial_detector=args.adv_detector,
        target_ai_prob=args.target_ai_prob,
        max_adv_changes=args.max_adv_changes,
        adv_min_similarity=args.adv_min_sim,
        importance_samples=args.importance_samples,
        seed=args.seed,
    )

    if args.output:
        with open(args.output, "w") as f:
            f.write(report.scrambled)
    else:
        sys.stdout.write(report.scrambled)
        if not report.scrambled.endswith("\n"):
            sys.stdout.write("\n")

    summary = {
        "edits": report.edits,
        "semantic_similarity": round(report.semantic_similarity, 4),
        "before": {
            k: {
                "ai_probability": round(v.ai_probability, 4),
                "label": v.label,
                "extras": v.extras,
            }
            for k, v in report.before.items()
        },
        "after": {
            k: {
                "ai_probability": round(v.ai_probability, 4),
                "label": v.label,
                "extras": v.extras,
            }
            for k, v in report.after.items()
        },
    }
    print(json.dumps(summary, indent=2), file=sys.stderr)
    if args.report:
        with open(args.report, "w") as f:
            json.dump({**summary, "log": report.log}, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
