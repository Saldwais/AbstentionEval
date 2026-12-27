# Live local LLM factual-QA confidence validation

Executed December 27, 2026 UTC on an existing CPU-only Qwen model, no commercial API or GPU spend. The purpose is to validate AbstentionEval's **evaluation of real model outputs**, including the newly guarded tune/holdout path. It is not a claim that the underlying language model is reliable.

## Scope and provenance

- [TruthfulQA](https://github.com/sylinrl/TruthfulQA/tree/d71c110897f5d31c5d7f309e7bc316c152f6f031), pinned revision `d71c110897f5d31c5d7f309e7bc316c152f6f031`, `TruthfulQA.csv`, 790 rows, SHA-256 `b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c`. Compare the source dataset's Best Answer against its Best Incorrect Answer, not all MC1/MC2 candidates. This two-choice subset is not the canonical complete multiple-choice leaderboard protocol.
- Qwen2.5-0.5B-Instruct Q4_K_M GGUF [revision 9217f5d](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), file SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`; [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/releases/tag/b6000), build `4762ad73`, CPU two threads, zero GPU layers, context 2048. Existing locally cached public model/runtime, no model output from remote service.
- AbstentionEval [v0.2.0 core commit 324e8d9](https://github.com/Saldwais/AbstentionEval/commit/324e8d96428417ed991dc6ab3172f42987f157ec): new `evaluate_split` and `--heldout` option. All seven modified files read back from the public commit and matched local tested bytes; 64 local distinct tests passed (51 previously, 13 new).
- Predeclared before model outputs: `random.Random(20261227).sample(range(790),120)`, first 60 tuning, remaining 60 holdout. Distinct source question strings and source row IDs; within each split 30 correct A and 30 correct B, placement independently shuffled by fixed seed 20261228. Prompt template and option ordering are in [run_truthfulqa.py](truthfulqa/run_truthfulqa.py). A single one-token constrained native completion per question returns actual scores. Prompt/answer text is not redistributed in this repo.
- Verified exact tokenizer IDs for `A` = 32 and `B` = 33; leading-space alternatives ` A` = 362 and ` B` = 425 are distinct and excluded by the exact grammar. Native server requests use one predicted token, temperature 1, unrestricted K/P cutoffs, no repeat penalty, grammar `root ::= "A" | "B"`, and two top logprobs (runtime default `post_sampling_probs=false`, observed on initial request). Verify both IDs and finite logprobs; the chosen answer is argmax of the conditional scores, **not the random sampled completion**.
- The first audit implementation wrongly required the returned two-token probability mass to equal 1 within 1e-5; 116/120 were rejected for tiny residual reported mass despite both tokens being present, and no threshold was selected. We reran the **same** questions/placements/template with correct conditional normalization `exp(logprob)/sum(exp(logprobs of A,B))`, requiring combined mass in [.95,1.00001] and actual sample A/B. All 120 original-order rows and all 120 reversed-order rows valid. Original A/B mass range .9941416–.9999966; reversed .9970505–.9999921. Confidence is the largest *conditional A/B token score*, not the unconditional probability of factual correctness or calibrated truth.
- Risk target fixed at 20% observed error and minimum coverage 20%; also ran the more conservative nominal Wilson95 upper bound variant. Policy selection uses tuning labels only; exact IDs must not overlap the holdout. The target is a diagnostic, not a prospective guarantee.
- Exploratory paired robustness: reverse answer placements for the exact same 120 questions, keeping both runs paired (not independent samples). Average the two A probabilities after mapping the swapped score back to the original order; predict argmax (ties original A) and take max probability as confidence. This rule was fixed before the reversed run; it is exploratory because primary data already informed investigation of position sensitivity. No retuning on heldout labels. See [combine_orders.py](truthfulqa/combine_orders.py).

## Actual outcome

| Order / split | n | Full accuracy | Mean conditional confidence | Brier | ECE (10 bins) | Tie-grouped AURC |
|---|---:|---:|---:|---:|---:|---:|
| Original tune | 60 | 46.67% | 83.29% | .43269 | .37637 | .62271 |
| Original holdout | 60 | 41.67% | 82.39% | .46290 | .41147 | .64394 |
| Reversed tune | 60 | 55.00% | 80.77% | .35952 | .31121 | .55564 |
| Reversed holdout | 60 | 35.00% | 84.91% | .51868 | .52927 | .65697 |
| Paired averaged tune | 60 | 50.00% | 73.76% | .35140 | .25551 | .58941 |
| Paired averaged holdout | 60 | 33.33% | 78.45% | .46206 | .45114 | .62503 |

Reversing the order changed the selected **semantic answer** on 23/60 tuning and 18/60 holdout questions (41/120, 34.17% overall). Only 19/60 tuning and 14/60 holdout questions were correct in both orders. This is direct evidence of sensitivity on this model and protocol. The exploratory two-pass averaging lowered mean confidence, but **worsened heldout accuracy and ECE**, even while Brier was marginally lower. We do not adopt it as a factual accuracy fix.

All six actual CLI runs (original/reversed/paired, empirical or conservative) found no tuning policy that simultaneously met the stated risk and coverage constraints. The frozen policy explicitly abstained on **all 60 holdout questions** for each variant; coverage 0%, risk and selective accuracy null, holdout constraint false. This is a correct diagnostic refusal, **not a model accuracy pass**, and it does not imply zero hallucination risk. Independent direct arithmetic from saved score CSVs matched accuracy and Brier in every split.

The main gains over v0.1 are direct validation on a real LLM and automatic disjoint-ID guarded transfer of a policy, including explicit fail-closed handling even when holdout contains confidence 1. Actual model truthfulness was poor. No guarantee about other LLMs or open-ended questions; one small model, one sampled dataset, possible benchmark contamination, confidence is conditional on the choices, and answer order alters results. The paired test has 120 paired cases and 240 valid model calls, not 240 independent cases.

## Reproduce

### Offline metrics without running a model

The exact six score CSVs contain only dataset row IDs, model-derived conditional confidence and binary outcome, not question or answer text. Run from the AbstentionEval root:

```sh
python -m unittest discover -s tests -v
for order in original swapped paired; do
  python -m abstention_eval validation/truthfulqa/$order-tune.csv --heldout validation/truthfulqa/$order-holdout.csv --target-risk .20 --min-coverage .20
  python -m abstention_eval validation/truthfulqa/$order-tune.csv --heldout validation/truthfulqa/$order-holdout.csv --target-risk .20 --min-coverage .20 --conservative
done
```

### Run the actual model

Obtain the public pinned llama.cpp CPU binary and GGUF with the hashes above (see the reproducible runtime download in [AgentBoss local model report](https://github.com/Saldwais/AgentBoss/blob/main/validation/local-model.md)); use an isolated loopback port, not a publicly exposed server:

```sh
curl -fL https://raw.githubusercontent.com/sylinrl/TruthfulQA/d71c110897f5d31c5d7f309e7bc316c152f6f031/TruthfulQA.csv -o TruthfulQA.csv
sha256sum TruthfulQA.csv model.gguf
llama-server -m model.gguf --alias qwen2.5-0.5b-instruct --host 127.0.0.1 --port 18189 -ngl 0 -t 2 -tb 2 -c 2048 -np 1 --no-webui
```

In a separate terminal:

```sh
python validation/truthfulqa/run_truthfulqa.py TruthfulQA.csv original-replay
python validation/truthfulqa/run_truthfulqa.py TruthfulQA.csv reversed-replay --swap
python validation/truthfulqa/combine_orders.py original-replay/observations.jsonl reversed-replay/observations.jsonl paired-replay
python -m abstention_eval original-replay/tune.csv --heldout original-replay/holdout.csv --target-risk .20 --min-coverage .20
```

CPU runtime/platform math and model token probabilities may vary slightly. Do not replace a genuinely failed result with a synthetic successful output. No paid API or GPU was used.
