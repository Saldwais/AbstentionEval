# AbstentionEval

[![AbstentionEval project showcase and documented evidence](docs/marketing/project-evidence.jpg)](https://github.com/Saldwais/AbstentionEval/blob/main/validation/rice-grain-case-study.md)

**[Explore the documented evidence](https://github.com/Saldwais/AbstentionEval/blob/main/validation/rice-grain-case-study.md)** · [View original project artwork](docs/marketing/project-cover.jpg)

[![tests](https://github.com/Saldwais/AbstentionEval/actions/workflows/ci.yml/badge.svg)](https://github.com/Saldwais/AbstentionEval/actions/workflows/ci.yml)

A small, dependency-free Python tool for measuring when a model should answer and when it should abstain. Rather than asking a model whether it is trustworthy, evaluate its confidence against known correctness labels and see how selective error and coverage change under different confidence thresholds.

**What it does:** computes accuracy, Brier score, equal-width expected calibration error (ECE), a full tie-aware risk–coverage curve, nominal Wilson uncertainty intervals for error rates, and exploratory threshold selection. It evaluates a fixed policy on a separately labeled held-out set.

**What it does not do:** fact-check text, generate correctness labels, query model providers, certify safety, or guarantee the absence of hallucinations. A high score on one dataset may not transfer to unfamiliar prompts.

## Quickstart

Python 3.10+. No packages, model keys, or network access are needed when running from source.

```sh
git clone https://github.com/Saldwais/AbstentionEval.git
cd AbstentionEval
python -m abstention_eval examples/validation.csv --target-risk 0.10 --output tuning.json
python -m abstention_eval examples/heldout.csv --threshold 0.9 --output heldout.json
python -m unittest discover -s tests -v
```

Optional install from source: `python -m pip install .` (may download build dependencies); then use `abstention-eval` in place of `python -m abstention_eval`. The package is not published to PyPI.

For a safer one-command tuning/holdout workflow, use v0.2's disjoint-ID check:

```sh
python -m abstention_eval examples/validation.csv --target-risk 0.1 --heldout examples/heldout.csv --output split.json
```

The new report includes both full reports, the threshold selected **only on the tuning CSV**, and separate descriptive tuning/holdout constraint flags. If tuning finds no qualifying policy, heldout is explicitly abstain-all (even for confidence 1); it never reselects a policy on holdout. IDs must be disjoint after whitespace trimming; this does not detect semantic near duplicates or dataset contamination. Old single-file commands and JSON schema remain unchanged.

The included data is entirely synthetic, deliberately showing a generalization gap:

| Dataset | Candidate predictions | Accuracy before abstention | Threshold | Answered | Risk among answered |
|---|---:|---:|---:|---:|---:|
| Threshold exploration | 12 | 58.3% | 0.90 | 4/12 | 0% |
| Held-out evaluation | 10 | 50% | 0.90 | 4/10 | 25% |

**The zero observed errors in the tiny tuning subset are not evidence of zero future risk.** Applying the same fixed 0.9 threshold to the held-out fixture reveals a 25% observed error rate. This demonstrates exactly why tuning and evaluation must be separate.

To explore a more conservative threshold based on the *upper end* of a nominal 95% Wilson interval, run:

```sh
python -m abstention_eval examples/validation.csv --target-risk 0.1 --min-coverage 0.2 --conservative
```

The synthetic sample is too small to support that requirement; the recommended action is abstain-all (`constraint_met: false`). That policy has no observed risk or selective accuracy because no answers are made; these fields are JSON null, not 0 or 100%.

## Data contract

Each CSV must have exactly three columns (any order):

```csv
id,confidence,correct
example-001,0.93,1
example-002,0.87,0
example-003,0.20,1
```

- `id`: nonempty unique identifier within the dataset.
- `confidence`: finite numeric probability in [0, 1] that the proposed answer is correct. Raw logits, token probabilities, and arbitrary ranking scores are not necessarily well-calibrated probabilities.
- `correct`: trusted binary label, 1/0 or true/false. Generate the labels independently using reliable ground truth, expert annotation, or a reproducible task-specific test. Unknown or unlabeled examples are not supported. Use candidate predictions captured before abstention; there is no label imputation.
- Invalid input raises an actionable error, including duplicate IDs, invalid labels, missing fields, NaN, and out-of-range probabilities.

Keep real labels and prompts local. The CLI does not transmit any data or require external API access. JSON reports contain aggregate metrics rather than sample IDs. The `--output` option refuses to overwrite an existing file.

## Metrics and policy

- **Full coverage accuracy** = number correct / sample size.
- **Brier score** = mean squared difference between confidence and binary correctness; smaller is better.
- **ECE** = weighted average of absolute bin mean-confidence minus bin accuracy. Empty bins are null. Bins are equal width, left-inclusive and right-exclusive except the final bin includes 1. ECE depends on the bin count and is not a complete assessment of calibration.
- **Coverage** = answered / total. **Selective risk** = wrong / answered. **Selective accuracy** = 1 - risk. The fixed decision rule is confidence >= threshold, so equal scores are never split.
- **Tie-grouped AURC** = sum of change in attainable coverage × risk at the new point, i.e., a right-endpoint empirical integral. Lower means fewer errors appear among high-confidence rows. This convention can differ from row-order AURC in other tools, especially with ties. Full-coverage accuracy still matters.
- **Nominal two-sided Wilson 95% intervals** describe individual threshold error proportions under independent binomial sampling. They are not simultaneous intervals across many examined thresholds. Dependence, label error, repeated prompts and selection bias weaken their interpretation.
- **Exploratory target-risk policy** finds the highest attainable coverage satisfying the observed risk cap (or nominal upper Wilson cap with `--conservative`) and minimum coverage. If no nonempty policy qualifies, report abstain-all and `constraint_met: false`. The cap does not establish prospective error guarantees.

### Python API

```python
from abstention_eval import Prediction, evaluate

records = [
    Prediction("a", 0.95, True),
    Prediction("b", 0.8, False),
    Prediction("c", 0.4, True),
]
report = evaluate(records, threshold=0.9)
print(report["policy"]["point"])

# Use evaluate_split(tuning_records, heldout_records, target_risk=0.10)
# for disjoint-ID guarded tuning and frozen holdout evaluation.
```

Risk–coverage is sorted by confidence (O(n log n)); reliability metrics use O(n log bins + bins) work. Reports retain one point per distinct confidence, so high-cardinality datasets create longer JSON. All computations are offline on labeled records.

## Real-data and real-model validation

- [External SMS classifier validation](validation/uci-sms-calibration.md): 1,032 held-out real labeled messages.
- [Live Qwen/TruthfulQA validation](validation/truthfulqa-local-llm.md): 120 paired real questions, actual conditional A/B token scores, guarded tuning/heldout policy, explicit evidence that this model failed the requested risk/coverage target.

## Responsible evaluation

Choose thresholds on representative validation data and evaluate the same fixed thresholds on independent held-out data. Check results by deployment-relevant slices, distribution shift, repeated-prompt correlation and labeling quality. Do not infer truthfulness or approve high-stakes deployment solely from these metrics. Treat confidence and thresholding as one layer alongside independent verification, human review, and action governance.

## License

MIT. Created by Saleh Aldwais. Original code; examples are synthetic and not real model-provider benchmarks.

## Subgroup evaluation

Supply a separate mapping file to see whether aggregate calibration hides differences between languages, datasets, or other labeled groups. No mapping needs to change the original prediction CSV.

```csv
id,group
example-1,ar
example-2,en
```

```sh
python -m abstention_eval examples/validation.csv --target-risk 0.1 --heldout examples/heldout.csv --groups groups.csv
```

Without `--heldout`, the mapping must contain exactly the IDs in the input CSV. With `--heldout`, it must contain exactly the held-out IDs. Each group uses the same global threshold; subgroup labels never tune that threshold. Missing, duplicate, and unexpected IDs are errors.

## Latest verification

On December 30, 2026, `python3 -m unittest discover -s tests -v`: **67/67 tests passed**. See [verification results](validation/2026-12-30-development.md). Subgroup results are descriptive and do not guarantee performance on new data.
