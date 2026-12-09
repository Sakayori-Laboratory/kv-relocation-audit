# Audit A3: Task-level viability

## Question

Does raw TX-B1 retain quality and speed under a recipient-prefix endpoint plus
continuation contract?

## Finding

All four frozen model/workload cells exceed the one-percentage-point quality
margin. Their parallel-prefill-minus-TX top-1 losses are `28.785`, `4.531`,
`6.007`, and `7.448` points across the primary SmolLM2 cell, Qwen-1.5B,
Qwen-7B-Instruct, and code-diff transfer audit. Greedy continuation agreement
is near zero. The primary 64-token cell turns a `1.346x` replay ratio into an
independently measured `1.014x` task ratio.

Claims: `C011`--`C014` and `C017`--`C018` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Preprocessing: `scripts/prepare_e4_wikitext.py`,
  `scripts/prepare_e4e_code_diff.py`,
  `scripts/prepare_qwen_replication_wikitext.py`, and
  `scripts/build_qwen_checkpoint_manifests.py`.
- Runners: `experiments/e4_wikitext_replay.py`,
  `experiments/e4e_code_diff_replay.py`, and
  `experiments/e5b_qwen_failure_anatomy.py`.
- Analyzers: `experiments/e4_analyze.py`,
  `experiments/e4e_analyze.py`, and
  `experiments/e5b_qwen_analyze.py`, plus
  `scripts/reanalyze_a3_compact.py`.
- Tests: `tests/test_e4_analyze.py`,
  `tests/test_e4_manifest_builder.py`,
  `tests/test_e4_runner_helpers.py`, `tests/test_e4e_analyze.py`,
  `tests/test_e4e_manifest_builder.py`,
  `tests/test_e4e_runner_helpers.py`,
  `tests/test_e5b_qwen_analyze.py`,
  `tests/test_e5b_qwen_failure_anatomy.py`,
  `tests/test_qwen_checkpoint_manifests.py`, and
  `tests/test_qwen_replication_manifest_builder.py`, plus
  `tests/test_remaining_compact_reanalysis.py`.

## Canonical evidence

- `experiments/public/A3_NATURAL_TEXT_PROTOCOL_SUMMARY.md`;
- `experiments/public/A3_QWEN_PROTOCOL_SUMMARY.md`;
- `experiments/public/A3_CODE_DIFF_PROTOCOL_SUMMARY.md`;
- `results/e4/analysis_v1/` for the frozen natural-text task audit;
- `results/e5b/qwen_replication_v1/` and
  `results/e4c_e5c/qwen7b_replication_v1/` for Qwen;
- `results/e4e/code_diff_replay_v1/` for code-diff transfer.

## Compatibility paths

Historical result paths retain the `E4`/`e4`, `E4E`/`e4e`, and Qwen family
names fixed by their prepared manifests. Public summaries state the
scientific contracts without bundling repository-administration history. The
reported code-diff pipeline above is included in full.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a3_compact.py --output runs/a3.json
python3 -m pytest -q \
  tests/test_e4_analyze.py tests/test_e4_manifest_builder.py \
  tests/test_e4e_analyze.py tests/test_e4e_manifest_builder.py \
  tests/test_e5b_qwen_analyze.py tests/test_remaining_compact_reanalysis.py
```

The compact command independently recomputes the four reported task cells,
their case-cluster intervals and exact-match counts, and the primary replay and
task ratios from the privacy-safe retained case tables.
