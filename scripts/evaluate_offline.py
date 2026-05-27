"""End-to-end evaluation that runs without HuggingFace access.

Uses HeuristicAIDetector (multi-feature, calibrated against NLTK Brown) and
TFIDFSemantic as the similarity guard. Runs the real DPPerturber and
AdversarialPerturber from the package.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from latent_scramble.candidates import WordNetCandidates
from latent_scramble.offline import (
    BROWN_BASELINE,
    HeuristicAIDetector,
    TFIDFSemantic,
    compute_baseline_from_corpus,
)
from latent_scramble.perturbers import AdversarialPerturber, DPPerturber


SAMPLES = [
    "The rapid development of artificial intelligence has led to numerous breakthroughs "
    "across various industries. Moreover, machine learning algorithms have revolutionized "
    "how we approach complex problems. These advances facilitate seamless integration of "
    "robust solutions, enhancing productivity significantly. Furthermore, the comprehensive "
    "ecosystem of cutting-edge tools empowers organizations to leverage data effectively. "
    "In conclusion, AI continues to transform our landscape in remarkable ways.",

    "Climate change represents one of the most pressing challenges of our time. "
    "Significantly, rising temperatures are causing substantial shifts in weather patterns "
    "globally. Additionally, melting ice caps and rising sea levels threaten coastal "
    "communities. Furthermore, governments and organizations must collaborate to implement "
    "comprehensive strategies. Notably, renewable energy solutions and sustainable practices "
    "offer pathways forward. Consequently, individuals can contribute by reducing their "
    "carbon footprint.",

    "Effective communication is essential in today's interconnected world. Furthermore, "
    "clear and concise messaging facilitates productive collaboration across diverse teams. "
    "Moreover, active listening plays a pivotal role in building meaningful relationships. "
    "Additionally, leveraging various communication channels enhances engagement. "
    "Specifically, written communication must be tailored to the audience for maximum "
    "impact. In conclusion, mastering communication skills is paramount for personal and "
    "professional success.",
]


def _load_brown_baseline_and_corpus():
    import nltk

    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    baseline = compute_baseline_from_corpus(brown.sents()[:5000])
    corpus = [" ".join(s) for s in brown.sents()[:2000]]
    return baseline, corpus


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default=None, help="Override sample text (single string)")
    parser.add_argument("--text-file", default=None, help="Read input text from a file")
    parser.add_argument("--epsilon", type=float, default=3.0)
    parser.add_argument("--dp-rate", type=float, default=0.25)
    parser.add_argument("--dp-min-sim", type=float, default=0.35)
    parser.add_argument("--adv-min-sim", type=float, default=0.30)
    parser.add_argument("--target-ai-prob", type=float, default=0.25)
    parser.add_argument("--max-adv-changes", type=int, default=25)
    parser.add_argument("--use-brown", action="store_true",
                        help="Recompute baseline + TF-IDF corpus from NLTK Brown (slower, more accurate)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.text:
        samples = [args.text]
    elif args.text_file:
        with open(args.text_file) as f:
            samples = [f.read()]
    else:
        samples = SAMPLES

    if args.use_brown:
        print("Computing baseline + TF-IDF corpus from Brown...")
        baseline, corpus = _load_brown_baseline_and_corpus()
    else:
        baseline = BROWN_BASELINE
        corpus = samples * 4  # bootstrap TF-IDF from the samples themselves

    print(f"baseline: {baseline}")
    detector = HeuristicAIDetector(baseline)
    semantic = TFIDFSemantic(corpus)
    wn = WordNetCandidates()

    def candidate_fn(text, s, e):
        return wn.for_word(text[s:e])

    rows = []
    for i, text in enumerate(samples, 1):
        before = detector.score(text)
        print()
        print("-" * 78)
        print(f"Sample {i} ({before.extras['n_words']} words)")
        print("-" * 78)
        print(f"ORIGINAL: {text}")
        print(f"BEFORE: AI-prob={before.ai_probability:.4f} ({before.label})  "
              f"tells={before.extras['tell_count']} sent_cv={before.extras['sent_cv']:.3f}")

        dp = DPPerturber(candidate_fn, semantic, epsilon=args.epsilon,
                         substitution_rate=args.dp_rate,
                         min_similarity=args.dp_min_sim, seed=args.seed + i)
        dp_res = dp.perturb(text)
        mid = detector.score(dp_res.text)
        print(f"AFTER DP  ({dp_res.edits} edits): AI-prob={mid.ai_probability:.4f} ({mid.label})")

        adv = AdversarialPerturber(candidate_fn, detector, semantic,
                                   min_similarity=args.adv_min_sim,
                                   max_changes=args.max_adv_changes,
                                   target_ai_prob=args.target_ai_prob,
                                   seed=args.seed + 100 + i)
        adv_res = adv.perturb(dp_res.text)
        final = detector.score(adv_res.text)
        print(f"AFTER ADV ({adv_res.edits} edits): AI-prob={final.ai_probability:.4f} ({final.label})")
        sem_sim = semantic.cosine(text, adv_res.text)
        print(f"semantic_sim(orig, final) = {sem_sim:.3f}")
        print(f"FINAL:    {adv_res.text}")

        rows.append((before.ai_probability, mid.ai_probability,
                     final.ai_probability, sem_sim,
                     dp_res.edits + adv_res.edits))

    print()
    print("=" * 78)
    print(f"{'sample':>7}  {'before':>8}  {'after DP':>9}  {'after ADV':>10}  {'sem_sim':>8}  {'edits':>5}")
    for i, (b, m, a, s, e) in enumerate(rows, 1):
        print(f"{i:>7d}  {b:>8.4f}  {m:>9.4f}  {a:>10.4f}  {s:>8.3f}  {e:>5d}")
    print("-" * 78)
    n = len(rows)
    print(
        f"{'mean':>7}  "
        f"{sum(b for b,*_ in rows)/n:>8.4f}  "
        f"{sum(m for _,m,*_ in rows)/n:>9.4f}  "
        f"{sum(a for _,_,a,*_ in rows)/n:>10.4f}  "
        f"{sum(s for *_,s,_ in rows)/n:>8.3f}  "
        f"{sum(e for *_,e in rows)/n:>5.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
