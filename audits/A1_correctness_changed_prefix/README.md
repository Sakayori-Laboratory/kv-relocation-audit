# Audit A1: Correctness and changed-prefix divergence

## Question

Do serial and chunked recipient-prefix paths agree under same-prefix controls,
and what changes when the causal prefix differs?

## Finding

Serial and chunked gold paths, model-native coordinate controls, and the
executable boundary path pass calibrated BF16 checks on both frozen models.
Position-corrected mapped states diverge once the recipient prefix changes;
the favorable discrete agreement in one synthetic cell does not remove its
boundary distribution shift.

Claims: `C001`, `C003`, `C004`, and `C006` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runners: `experiments/e0_correctness.py`,
  `experiments/e0_long_coordinate_control.py`,
  `experiments/e0_verified_replay.py`,
  `experiments/e2_transplant_quality.py`,
  `experiments/e2_transplant_quality_full.py`,
  `experiments/e2_matched_context_stress.py`,
  `experiments/e2_frontier_refinement.py`,
  `experiments/e2_second_model_replication.py`, and
  `experiments/e2_teacher_forced_diagnostic.py`.
- Analysis and theory: `experiments/e2_analyze.py`,
  `experiments/e2_analyze_v2.py`, `scripts/reanalyze_a1_compact.py`, and
  `theory/rope_prefix_counterexample.py`.
- Tests: `tests/test_verified_replay.py`, `tests/test_e2_full_helpers.py`,
  `tests/test_second_model_helpers.py`,
  `tests/test_rope_prefix_counterexample.py`, `tests/test_hf_rope_utils.py`,
  `tests/test_hf_qwen_utils.py`, `tests/test_cases.py`, and
  `tests/test_metrics.py`, and `tests/test_remaining_compact_reanalysis.py`.

## Canonical evidence

- numerical controls and quality summaries under `results/derived/`;
- frozen raw controls and changed-prefix sweeps indexed by
  `results/raw/INDEX.csv`;
- the executable counterexample in `theory/rope_prefix_counterexample.py`.

## Compatibility paths

The immutable implementations retain the stems `experiments/e0_*` and
`experiments/e2_*`. These names are evidence keys, not public audit numbers.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a1_compact.py --output runs/a1.json
python3 -m pytest -q \
  tests/test_metrics.py tests/test_remaining_compact_reanalysis.py
```

The compact command recomputes the two reported layer-error curves and checks
the same-prefix controls, long-coordinate control, verified replay, and the
explicit counterexample without relying on machine provenance. Regenerating
new tensor payloads requires a fresh GPU run with the pinned public assets in
`REPRODUCE.md`.
