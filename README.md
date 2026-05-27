# latent-scramble

Post-hoc text perturbation that aims to defeat AI-content detectors while preserving meaning.

Two perturbation passes operate on already-generated text (no access to the original model needed):

1. **Differentially-private substitution.** For each chosen position, candidate replacements are sampled via the *exponential mechanism* with utility = semantic similarity to the original sentence. Lower `epsilon` = more noise = stronger scrambling.
2. **Adversarial substitution.** Words are ranked by their importance to the detector (drop in AI-probability when the word is masked), then greedy substitutions are applied to drive the detector's score down, subject to a semantic-similarity floor.

Both passes draw candidates from WordNet, a masked language model (BERT), or both, and are constrained by a sentence-embedding similarity guard (MiniLM mean-pooled cosine).

Detectors evaluated against:
- `openai-community/roberta-base-openai-detector` (RoBERTa-based, classic OpenAI GPT-2 detector)
- A perplexity + burstiness heuristic computed against GPT-2 (Binoculars/GPTZero-style)

## Status

Research / educational. The goal is to study where current AI-content detectors break: detector outputs are widely known to be unreliable, and this codebase is intended to make that visible end-to-end so people don't over-rely on them.

## Install

```bash
pip install -e .
# or
pip install -r requirements.txt
```

On first run the WordNet corpus is downloaded automatically via NLTK. The HuggingFace models (`roberta-base-openai-detector`, `gpt2`, `bert-base-uncased`, `all-MiniLM-L6-v2`) are pulled on first use.

## CLI

```bash
echo "The rapid development of artificial intelligence has led to numerous breakthroughs..." | scramble
```

Common flags:

```
--epsilon FLOAT          DP epsilon; lower = more scrambling (default 1.0)
--no-dp                  skip the DP pass
--no-adversarial         skip the adversarial pass
--target-ai-prob FLOAT   adversarial early-stop threshold (default 0.3)
--max-adv-changes INT    cap on adversarial substitutions (default 40)
--candidates {wordnet,mlm,both}
--detectors {roberta,perplexity,both}
--adv-detector {roberta,perplexity}
--report PATH            write a JSON report including the full edit log
--device cuda|cpu|mps
--seed INT
```

The scrambled text goes to stdout (or `--output`); a JSON summary of before/after detector scores is printed to stderr.

## Library

```python
from latent_scramble import RobertaDetector, PerplexityDetector, Scrambler

detectors = {
    "roberta": RobertaDetector(),
    "perplexity": PerplexityDetector(),
}
scr = Scrambler(detectors=detectors, candidate_source="wordnet")
report = scr.scramble(
    text,
    dp_epsilon=1.0,
    adversarial=True,
    adversarial_detector="roberta",
    target_ai_prob=0.3,
)
print(report.scrambled)
print(report.before["roberta"].ai_probability, "->", report.after["roberta"].ai_probability)
```

`ScrambleReport` exposes `original`, `scrambled`, `edits`, `semantic_similarity`, `before`/`after` detector results, and a `log` of per-edit metadata.

## Evaluation

```bash
python scripts/evaluate.py --epsilon 1.0 --candidates wordnet
```

Prints original vs. scrambled text and the AI-probability shift per detector.

## Tests

Smoke tests (no model downloads) verify span handling and the perturber control flow with fake detectors / semantic guards:

```bash
python tests/test_smoke.py
# or
pytest tests/
```

## Layout

```
latent_scramble/
  detectors.py     RoBERTa OpenAI detector + perplexity/burstiness detector
  candidates.py    WordNet + masked-LM candidate generators
  semantic.py      MiniLM mean-pooled cosine similarity guard
  perturbers.py    DPPerturber (exponential mechanism) + AdversarialPerturber (greedy)
  pipeline.py      Scrambler: compose DP and adversarial passes, run before/after eval
  cli.py           argparse CLI
scripts/evaluate.py
tests/test_smoke.py
```

## Notes on the techniques

- The DP mechanism implemented here is the *exponential mechanism* over candidate substitutions, scored by semantic-similarity utility. This is in the spirit of the SANTEXT / MADLIB family of word-level DP-text mechanisms, with utility computed in sentence-embedding space rather than over a single token embedding. The privacy guarantee strictly applies per-substitution-decision; it is not a release-level DP guarantee for the whole document unless you account for composition.
- The adversarial procedure is a greedy black-box attack: per-word importance via masked-deletion deltas + candidate enumeration + the lowest-AI-probability replacement that clears the similarity floor. This is the TextFooler / BERT-Attack lineage adapted to detector-evasion as the objective.
