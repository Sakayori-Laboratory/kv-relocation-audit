# E6 factorial secondary analysis

## Scope

This is an append-only, CPU-only, post-hoc secondary analysis of the already
frozen E6 case artifacts. It executed **zero model forwards**, used no GPU, and
did not modify the canonical E6 protocol, raw evidence, or aggregate results.

The 12 factorial cells are oracle hybrid cache states, not executable repairs.
Logical overwritten-state fraction is not recomputation, FLOPs, HBM traffic,
latency, or a deployable speedup budget.

## Reconciled result

All 90 physical case hashes match the frozen completion evidence. The complete
case-by-path matrix, both greedy EM references, state budgets, pointwise and max-T simultaneous intervals, and predeclared product residual reconcile with the frozen E6
aggregates within absolute tolerance `1e-12`;
the maximum observed numerical difference is
`1.1102230246251565e-16`.

The frozen tiny tail-5/middle/V-only cell overwrites
`0.424005%` of logical
state, recovers `38.00%` of the raw-to-gold
accuracy gap, and obtains PF-split EM64 `0/30`. Its recovery is
`-17.16` points relative to the
predeclared multiplicative marginal diagnostic (95% CI
`[-19.75,
-14.46]`).

## Post-hoc DiDs

`factorial_interactions.csv` contains all 15 conditional two-factor faces and
three token-contrast three-way differences-in-differences on the original
accuracy scale. Positive values mean a positive departure from additive
accuracy differences under the row's explicit expansion orientation.

These interactions were not predeclared, receive unadjusted paired
seed-stratified percentile intervals, and are descriptive only. The token factor
has three levels, so there is no unique global token interaction without an
explicit contrast. Accuracy ceiling compression may affect contrasts involving
the full-gold cell. E6's frozen product residual remains the primary composition
diagnostic.

## Files

- `analysis.json`: sources, validation record, anchors, cell summaries,
  composition diagnostic, interaction contract, and scope.
- `factorial_cells.csv`: all 12 factorial cells plus the raw control, including
  accuracy, pointwise recovery intervals, frozen 12-cell max-T simultaneous
  recovery intervals, logical state, and both EM64 references. Raw is outside
  the oracle family and has blank max-T fields.
- `factorial_interactions.csv`: 18 post-hoc accuracy-scale DiD rows with paired
  percentile intervals.
- `factorial_heatmap.pdf` and `factorial_heatmap.png`: shared-color two-facet
  full-size supplement figure.
- `factorial_heatmap_compact.pdf` and `factorial_heatmap_compact.png`: 3:1
  column-scale companion designed for side-by-side main-paper placement.
- `figure_contract.md`: visual and claim contract with caption-ready wording.
- `manifest.json`: frozen source hashes, generator hash, and output hashes.

## Reproduce

From the repository root:

```bash
python3 scripts/analyze_e6_factorial_secondary.py
pytest -q tests/test_e6_factorial_secondary.py
```
