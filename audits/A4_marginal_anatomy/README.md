# Audit A4: Marginal failure anatomy

## Question

Which token positions, layer blocks, and K/V components have causal leverage
under recipient-gold oracle replacement, and which effects transfer?

## Finding

The copied-span tail matters more than an equal-size front mask or an
error-magnitude ranking across all three tested models. Raw-K/gold-V has much
higher aggregate recovery than gold-K/raw-V. The initially selected
proportional depth block transfers weakly to Qwen, motivating the separately
frozen depth-location follow-up in Audit A8. Tail recovery is strongest early
in the continuation and decays with horizon.

Claims: `C015`, `C016`, and `C021` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runners: `experiments/e5_failure_anatomy.py` and
  `experiments/e5b_qwen_failure_anatomy.py`.
- Analyzers: `experiments/e5_analyze.py`,
  `experiments/e5b_qwen_analyze.py`, and
  `scripts/analyze_e5_horizon_secondary.py`.
- Public compact reanalysis: `scripts/reanalyze_a4_compact.py`, which
  independently rebuilds the case-paired bootstrap, max-T family, planned
  contrasts, and frozen interpretation from the retained derived table.
- Tests: `tests/test_cache_interventions.py`,
  `tests/test_e5_analyze.py`, `tests/test_e5_failure_anatomy.py`,
  `tests/test_e5_horizon_secondary.py`,
  `tests/test_e5b_qwen_analyze.py`, `tests/test_compact_reanalysis.py`, and
  `tests/test_e5b_qwen_failure_anatomy.py`.

## Canonical evidence

- `experiments/public/A4_MARGINAL_ANATOMY_PROTOCOL_SUMMARY.md`;
- `results/e5/causal_patching_v1/case_rows.csv` and `analysis.json` for the
  independently reanalyzable 27-path SmolLM2 audit;
- `results/e5b/qwen_replication_v1/` and
  `results/e4c_e5c/qwen7b_replication_v1/` for Qwen transfer;
- `results/secondary/e5_horizon_v1/` for the labeled post-hoc horizon
  diagnostic.

## Compatibility paths

Historical result paths retain the `E5`/`e5` family and the Qwen prepared-run
names. The public summary records the scientific intervention and inference
contract. Gold-state hybrids are causal probes, not reachable repair
implementations.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a4_compact.py --output a4_compact_check.json
python3 -m pytest -q \
  tests/test_compact_reanalysis.py \
  tests/test_e5_analyze.py tests/test_e5_horizon_secondary.py \
  tests/test_e5b_qwen_analyze.py
```
