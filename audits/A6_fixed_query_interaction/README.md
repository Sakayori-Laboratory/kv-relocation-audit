# Audit A6: Fixed-query K/V interaction

## Question

Under recipient-gold and raw-query anchors, how large are the realized local K,
V, and interaction terms?

## Finding

With the recipient-gold query fixed, the realized V-injection effect is
`1.862x` the K-gating effect, yet raw-K attention has `3.841%` normalized JS
and fails the one-percent near-gold descriptor. The interaction term is about
as large as the K term, and the V/K ratio falls to `1.097` under the raw-query
anchor. The decomposition is local and anchor-dependent; it is not an
intrinsic sensitivity or rollout attribution.

Claim: `C020` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runner: `experiments/e7_fixed_query_attention.py`.
- Analyzer: `experiments/e7_analyze.py`.
- Public compact reanalysis: `scripts/reanalyze_a6_compact.py`, which
  rebuilds all case-level scalar bootstrap summaries and verifies the retained
  layer table and frozen descriptors without raw attention tensors.
- Tests: `tests/test_e7_analyze.py`, `tests/test_compact_reanalysis.py`, and
  `tests/test_e7_fixed_query_attention.py`.

## Canonical evidence

- `experiments/public/A6_FIXED_QUERY_PROTOCOL_SUMMARY.md`;
- `results/e7/fixed_query_attention_v1/case_rows.csv`;
- `results/e7/fixed_query_attention_v1/analysis.json`;
- `results/e7/fixed_query_attention_v1/layer_rows.csv`.

## Compatibility paths

Historical result paths retain the `E7`/`e7` family. The public summary and
sanitized receipt chain retain the scientific contract and case/hash identity
without repository-administration metadata; the runner, analyzer, and tests
are included.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a6_compact.py --output a6_compact_check.json
python3 -m pytest -q tests/test_compact_reanalysis.py tests/test_e7_analyze.py
```
