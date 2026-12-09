# Audit A5: Factorial composition

## Question

How do selected token, layer, and component interventions interact in the
complete `3 x 2 x 2` factorial grid?

## Finding

The final-5.1%-position, selected-layer, V-only intersection touches `0.424%`
of logical state cells and recovers `38.0%` of the raw-to-gold accuracy gap.
It falls `17.2` points below the predeclared product diagnostic. Factorial
contrasts locate the strongest subadditivity in token-by-layer scope; the
component axis is closer to separable. Logical state fraction is not a compute
or latency fraction.

Claim: `C019` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runner: `experiments/e6_factorial_anatomy.py`.
- Canonical analyzer: `experiments/e6_analyze.py`.
- Public retained-evidence wrapper:
  `scripts/reanalyze_a5_public.py`; it calls the canonical analyzer and
  reconstructs the omitted E5-parent equality check from the hash-bound E6
  anchor attestations, then requires byte-identical regenerated outputs.
- Secondary analyzer: `scripts/analyze_e6_factorial_secondary.py`.
- Tests: `tests/test_e6_analyze.py`,
  `tests/test_e6_factorial_anatomy.py`, and
  `tests/test_e6_factorial_secondary.py`, plus
  `tests/test_reanalyze_a5_public.py`.

## Canonical evidence

- `experiments/public/A5_FACTORIAL_PROTOCOL_SUMMARY.md`;
- `results/e6/factorial_anatomy_v1/analysis.json` and its path/contrast tables;
- `results/secondary/e6_factorial_v1/` for the complete 12-cell analysis and
  tables.

## Compatibility paths

Historical result paths retain the `E6`/`e6` family. The public summary
records the frozen factorial contract, and the raw suite remains linked
case-by-case to its immutable anatomy anchors.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a5_public.py \
  --output-root checks/a5_primary
python3 -m pytest -q \
  tests/test_e6_analyze.py tests/test_e6_factorial_secondary.py \
  tests/test_reanalyze_a5_public.py
```
