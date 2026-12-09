# Audit A9: Continuation-horizon boundary

## Question

Across `H = 1, 4, 16, 64, 256`, is there any joint quality--latency operating
point, and what remains if replay work is analytically free?

## Finding

No measured horizon passes both sides of the contract. `H=1` and `H=4` retain
statistically supported latency gains while failing quality severely. From
`H=16` onward the simultaneous task-ratio interval includes one and greedy
parallel-prefill/TX agreement is `0/90`. An analytical zero-replay composite
reaches only `1.03865x` at `H=64` and `1.00951x` at `H=256`.

Claims: `C024` and `C025` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runner: `experiments/e11_continuation_horizon.py`.
- Analyzers: `experiments/e11_analyze.py` and
  `experiments/e11_finalize_analyze_v1_4_1.py`.
- Tests: `tests/test_e11_analyze.py`,
  `tests/test_e11_continuation_horizon.py`, and
  `tests/test_e11_finalization_analysis_amendment.py`.

## Canonical evidence

- `experiments/public/A9_HORIZON_PROTOCOL_SUMMARY.md`;
- `results/e11/continuation_horizon_v1_4_1/analysis.json`;
- `horizon_rows.csv`, `fallback_rows.csv`, and `ceiling_rows.csv` in the same
  directory;
- the complete retained raw trajectory and receipt chain under `results/raw/`.

## Compatibility paths

Historical result filenames retain the `E11`/`e11` family. The public
summary records the final scientific contract; the retained raw
manifest, completion ledger, cases, and final analysis carry the result. Its
cumulative timing trajectory is an independent remeasurement; it reproduces
the primary audit's quality arrays through 64 tokens but is not pooled with
that standalone latency experiment.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 -m pytest -q \
  tests/test_e11_analyze.py \
  tests/test_e11_finalization_analysis_amendment.py
```
