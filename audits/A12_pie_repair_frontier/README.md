# Audit A12: held-out PIE repair frontier

## Question

Does forwarding a larger contiguous suffix create a quality--speed operating
point under the endpoint-complete continuation contract?

## Finding

No tested budget passes both gates. A12 fixes five standard-forward-reachable
budgets---the final 10%, 30%, 50%, 70%, or 90% of the unchanged suffix---on
180 released PIE insertion cases that do not overlap any A11 case. At H=64,
the 10%--70% paths remain faster than one-chunk target-prefix PF, with
PF/candidate ratios from `1.094x` to `1.020x`, but greedy EM64 ranges from
`54.44%` to `63.89%`. The 90% path reaches the largest EM64 (`65.00%`) and
token agreement (`81.64%`), while its task ratio falls to `0.991x`; PF is then
faster. Its mean top-1 loss is `0.729` percentage points and the simultaneous
upper bound is `0.981` points, so the remaining failure is the frozen EM64
criterion rather than the mean-loss criterion.

Claims: `C030` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Preprocessing and held-out manifest construction:
  `experiments/pie_repair_frontier/prepare_manifest.py` and the portable
  `prepare_manifest_public.py` entry point.
- Runner: `experiments/pie_repair_frontier/run.py`, invoked for a new
  run through `run_public.py`.
- Analyzer: `experiments/pie_repair_frontier/analyze.py`, invoked for fresh
  outputs through `analyze_public.py`.
- Compact no-forward verifier:
  `experiments/pie_repair_frontier/verify_compact_results.py`.
- Tests: `tests/test_pie_repair_frontier.py` and
  `tests/test_pie_repair_frontier_public.py`, plus
  `tests/test_pie_repair_frontier_compact.py`.

These are the complete paper-bearing A12 code paths. They use the public
protocol binding and pinned public assets rather than a private execution
workspace.

## Canonical evidence

- `experiments/pie_repair_frontier/PUBLIC_PROTOCOL_SUMMARY.json`;
- `results/a12/pie_repair_frontier_v1/manifest.json`;
- `results/a12/pie_repair_frontier_v1/analysis/analysis-final.json`;
- `results/a12/pie_repair_frontier_v1/analysis/frontier-rows.csv`.

The privacy-safe protocol summary binds the canonical frozen protocol. The
private administrative bytes are not redistributed; the package installs the
public scientific summary at the compatibility path and records both hashes in
`experiments/public/PROTOCOL_BINDINGS.json`. The manifest has SHA-256
`1aa046d09cfd1b62d4f9cdcf165c6491098993af871de1d5939627f63b924c6b`.
The formal completion receipt, analysis, and frontier-table SHA-256 values are
`f2395eb120589d4edb83b4977e592b24a2f6c173424ad96cde33a37032cf899f`,
`14a29bbe83c32c7fce59afece36ff7fe5037d8f550eb407110aafb35af390348`,
and `62a814966165990d46734edb31d48abafe277b9c7f07e9a427b1dfef039dd95b`.

## Provenance

A12 was designed after A11, then frozen before any A12 model forward. Its
manifest excludes all 193 A11 control, formal, and warm-up indices before
sampling 193 new indices; the formal sets contain 180 cases each and have zero
overlap. All five budgets were run regardless of intermediate outcomes. Twelve
controls passed, all 180 formal files completed, and the failure directory is
empty. The max-T family jointly covers five paths at four horizons.

## Compatibility paths

The public protocol summary and result files keep the historical
`experiments/pie_repair_frontier` and `results/a12/pie_repair_frontier_v1`
names. Audit A12 is a semantic navigation label.

## Scope

This audit covers contiguous, full-layer suffix forwarding in one released
Python insertion setting, one DeepSeek-Coder-1.3B checkpoint, BF16 batch-one
eager execution, and H in `{1, 4, 16, 64}`. It does not test dispersed causal
anchors, learned correction, selected layers or components, other edit types,
or production serving. The non-monotone quality estimates do not establish a
general law of recomputation budget; they show that this frozen contiguous
family has no measured joint point.

## Verify

Verify the reported aggregate and its bound evidence chain:

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 -m pytest -q \
  tests/test_pie_repair_frontier.py \
  tests/test_pie_repair_frontier_public.py
python3 experiments/pie_repair_frontier/prepare_manifest_public.py --help
python3 experiments/pie_repair_frontier/run_public.py --help
python3 experiments/pie_repair_frontier/analyze_public.py --help
python3 experiments/pie_repair_frontier/verify_compact_results.py \
  --case-rows results/a12/pie_repair_frontier_v1/analysis/case-rows.csv \
  --frontier-rows results/a12/pie_repair_frontier_v1/analysis/frontier-rows.csv \
  --analysis results/a12/pie_repair_frontier_v1/analysis/analysis-final.json
```

The compact verifier recomputes every H=64 point estimate from the 180
casewise rows, checks the retained four-horizon simultaneous bounds against
the final analysis, and reevaluates all quality, speed, and joint gates.
`PUBLIC_PROTOCOL_SUMMARY.json`, the held-out manifest, frontier and casewise
tables, final analysis, and receipt digests additionally preserve the reported
evidence chain. The public adapters reconstruct the A11 exclusion set and
the held-out A12 selection from hash-pinned public inputs, then call the
included paper-bearing runner and analyzer. Exact commands and stage order are
in `REPRODUCE.md`.
