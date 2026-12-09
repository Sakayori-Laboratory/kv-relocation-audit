# Audit A8: Shifted depth locus

## Question

Does Qwen lack concentrated depth sufficiency, or does the high-recovery locus
move relative to the original proportional block?

## Finding

A separately frozen six-block sweep finds the later layers 14--18 recover
`101.2%` of the aggregate top-1 gap in Qwen-1.5B and `94.2%` in
Qwen-7B-Instruct, significantly exceeding the original layers 9--13 block in
both checkpoints. Recovery is deliberately unclipped; values above 100% can
occur because this metric normalizes aggregate top-1 accuracy and does not
claim state equivalence to parallel prefill.

Claim: `C023` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runner: `experiments/e10_qwen_layer_sweep.py`.
- Analyzers: `experiments/e10_qwen_layer_sweep_analyze.py`,
  `experiments/e10_qwen_layer_sweep_analyze_v1_1_1.py`, and
  `experiments/e10_qwen_layer_sweep_analyze_v1_1_2.py`.
- Public compact reanalysis: `scripts/reanalyze_a8_compact.py`, which
  rebuilds both model curves, the joint 12-condition max-T family, planned
  contrasts, and frozen depth labels from the retained case tables.
- Tests: `tests/test_e10_qwen_layer_sweep.py`,
  `tests/test_e10_qwen_layer_sweep_analyze.py`, and
  `tests/test_e10_analysis_amendment.py`, plus
  `tests/test_compact_reanalysis.py`.

## Canonical evidence

- `experiments/public/A8_QWEN_DEPTH_PROTOCOL_SUMMARY.md`;
- `results/e10/qwen1p5b_layer_sweep_v1_1_2/case_rows.csv` and `analysis.json`;
- `results/e10/qwen7b_layer_sweep_v1_1_2/case_rows.csv` and `analysis.json`;
- `results/e10/qwen_layer_sweep_v1_1_2/cross_model_analysis.json`.

## Compatibility paths

Historical result filenames retain the `E10`/`e10` family. The public
summary records the final scientific grid and scope without private execution
administration. The runner and all final analyzer versions are included. This
follow-up was frozen after the weak transfer of the original proportional
block was observed.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a8_compact.py --output a8_compact_check.json
python3 -m pytest -q \
  tests/test_compact_reanalysis.py \
  tests/test_e10_qwen_layer_sweep_analyze.py \
  tests/test_e10_analysis_amendment.py
```
