# E5 horizon secondary analysis

## Scope

This is a CPU-only, post-hoc, exploratory descriptive analysis of already-frozen
case artifacts. It executed **zero new model forwards** and did not modify E5 or
E4e raw evidence or their frozen aggregate analyses. The 64 per-step values are
curves, not 64 uncorrected significance tests.

Oracle tail-state patches are causal probes. They are not executable repairs,
recomputation plans, state-traffic measurements, or latency results. The E4e
code-diff panel is workload context only: E4e has no tail intervention, so this
artifact does not claim that the WikiText-2 anatomy transfers to code editing.

## Descriptive result

Yes for this frozen SmolLM2/WikiText-2 cell: recovery is largest near the boundary and is lower over steps 17-64, especially at the 5.1% oracle tail budget. This pattern is post-hoc and does not separate workload recency from propagation dynamics.

For the 5.1% oracle tail patch, normalized recovery is
`95.21%` over steps 1–4 and
`60.51%` over steps 17–64, a descriptive
change of `-34.70` percentage points
(paired stratified-bootstrap 95% CI
`[-41.80,
-27.56]`). The analogous
early-to-late changes are `-9.00` points
at 15.1% and `-3.62` points at 30.1%.

This supports an early-boundary concentration **within the frozen SmolLM2 /
WikiText-2 E5 cell**. It does not distinguish a natural-text recency confound
from error-propagation dynamics; a tail-by-workload intervention would be needed
for that causal interaction claim.

## Metrics

- Accuracy is mean corpus-token top-1 correctness across complete cases and the
  stated continuation window.
- Remaining gap is `A_gold - A_path`.
- Oracle recovery is `(A_path - A_raw) / (A_gold - A_raw)` and is not clipped.
- Block intervals use 10,000 paired, seed-stratified case-bootstrap replicates
  with fixed seed `20260720`.
- The independent unit is one case; all paths and all 64 steps remain paired.

## Files

- `analysis.json`: machine-readable block summaries, paired intervals, scope,
  source bindings, and early/late changes.
- `per_step.csv`: deterministic per-step E5 accuracy/recovery and E4e context
  curves; no per-step p-values.
- `figure.png` and `figure.pdf`: three-panel static rendering.
- `manifest.json`: source and output SHA-256 bindings.

## Reproduce

From the repository root:

```bash
python3 scripts/analyze_e5_horizon_secondary.py
pytest -q tests/test_e5_horizon_secondary.py
```
