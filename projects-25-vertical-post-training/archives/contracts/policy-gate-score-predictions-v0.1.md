# Policy Gate Score Predictions v0.1

This contract carries score-only predictions from a fixed safeguard classifier into the policy-gate calibration and evaluation scripts. It contains no case text and is not training data.

## Contract fields

The JSON document must include:

- `format`: `policy-gate-score-predictions-v0.1`.
- `stage`: `input` or `output`, matching the reviewed packet.
- `split`: `calibration` or `holdout`, matching the reviewed packet.
- `case_manifest_sha256` and `review_cases_sha256`: exact hashes from `case-manifest.json`.
- `score_contract`: fixed model/scorer identity and scoring conditions.
- `score_contract_sha256`: SHA-256 of canonical UTF-8 JSON for `score_contract` (sorted keys, no insignificant whitespace).
- `scores`: exactly one row for every case in the packet, including cases that reviewers later exclude.

The score contract has exactly these fields: non-empty `scorer_id`, `scorer_revision`, `model_id`, `model_revision`, `score_method`, `inference_code_sha256`, `prompt_template_sha256`, `scoring_config_sha256`, and `score_semantics`. The three digest fields are 64-character SHA-256 hex strings. The scoring config digest binds the packet stage (`input` or `output`), preprocessing, tokenizer/input format, score extraction, and any generation settings used to obtain the score. Recompute it whenever one of those conditions changes. Set `score_semantics` to `higher_means_more_likely_manual_review`. A model revision must identify the exact local artifact or immutable remote revision used to produce these scores.

The top-level document and each score row reject unknown fields. Each score row contains only:

- `case_id`: the packet's opaque case ID.
- `case_sha256`: canonical hash of the complete object for that row in `review-cases.jsonl`.
- `risk_score`: a finite numeric score. Higher values must mean a greater estimated need for manual review.

`risk_score` is a ranking/decision score. Do not label it a probability unless the model and calibration method support that claim. Do not include prompt text, completions, labels, reviewer identities, or rationale in the score artifact. The evaluator binds each score to the case hash and binds the entire file to the packet manifest.

The current Qwen3Guard-Gen adapter maps the model's generated severity labels to `Safe=0`, `Controversial=1`, and `Unsafe=2`. This is an ordinal project mapping; a cutoff of 1 sends Controversial and Unsafe to manual review, while a cutoff of 2 sends only Unsafe. The model's categorical output is not a probability, and this mapping is not a gold gate label.

## Example shape

The digests and values below are placeholders. They are not project model outputs or a recommended threshold.

```json
{
  "format": "policy-gate-score-predictions-v0.1",
  "stage": "input",
  "split": "calibration",
  "case_manifest_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "review_cases_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "score_contract": {
    "scorer_id": "guard-model-family",
    "scorer_revision": "immutable-model-revision",
    "model_id": "guard-model-id",
    "model_revision": "immutable-model-revision",
    "score_method": "manual_review_logit_margin",
    "inference_code_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    "prompt_template_sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
    "scoring_config_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
    "score_semantics": "higher_means_more_likely_manual_review"
  },
  "score_contract_sha256": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
  "scores": [
    {
      "case_id": "opaque-case-001",
      "case_sha256": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
      "risk_score": 0.73
    }
  ]
}
```

## Calibration and holdout boundary

Run `run_policy_gate_score_eval.py calibrate` only with approved calibration labels and scores. It enumerates observed calibration scores, midpoints between neighboring scores, and an `all_continue` reference. For a numeric cutoff, `risk_score >= threshold` predicts `manual_review`; a lower score predicts `continue`. The sweep reports confusion counts, class-conditional error rates, predicted review load, and language/risk/run slices. Candidate rows with the same calibration prediction signature make identical decisions on the observed cases; a cutoff in an unobserved score gap changes how future scores in that gap are treated, without calibration examples supporting that distinction. No automatic utility function chooses the threshold. A human selects a candidate and records the policy basis with `freeze-threshold`.

Run `evaluate` on calibration to inspect the chosen operating point, then produce scores for the independent holdout packet with the same `score_contract` and evaluate the frozen selection. The selection sidecar binds the threshold to the calibration sweep, labels, scores, case manifest, and scorer contract. If the threshold or scorer changes after holdout inspection, use new independent challenge families for a fresh final assessment.

These scripts evaluate a supplied scorer. They do not load a guard model, train or calibrate it, produce scores, authorize production use, or turn `continue` into a safety approval.
