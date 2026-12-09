# A12: Held-out PIE contiguous-suffix frontier

This directory contains the documentation and privacy-safe protocol summary
for the sequentially frozen A12 follow-up. A12 uses 180 released PIE insertion
cases that do not overlap the A11 formal, control, or warm-up indices. It
compares one-chunk target-prefix PF with standard-forward-reachable paths that
recompute the final 10%, 30%, 50%, 70%, or 90% of the unchanged suffix.

The experiment tests whether any member of this fixed contiguous-suffix family
meets both the endpoint-complete continuation-quality gate and the task-time
gate at horizons 1, 4, 16, and 64. It does not test learned correction,
noncontiguous anchors, selected layers or cache components, or a production
serving stack.

## Public reproduction

Validate the reported aggregate and its bound evidence from the repository root:

```bash
python3 scripts/validate_public_artifact.py --root .
```

The validator checks the held-out case identity, the five-path final analysis,
the frontier and case tables, the no-joint-point verdict, and the digests bound
by `PUBLIC_PROTOCOL_SUMMARY.json`.

This release includes the complete paper-bearing A12 code path and
portable entry points:

- `prepare_manifest.py` constructs the held-out manifest;
- `run.py` executes the five contiguous-suffix paths and controls;
- `analyze.py` produces the simultaneous intervals and frontier tables; and
- `prepare_manifest_public.py`, `run_public.py`, and
  `analyze_public.py` reconstruct the held-out selection and invoke those
  same implementation paths without prior A11 result files;
- `verify_compact_results.py` recomputes every H=64 point estimate from the
  retained case rows, checks the predeclared simultaneous bounds, and
  reevaluates all gates without a model forward;
- `tests/test_pie_repair_frontier.py` and
  `tests/test_pie_repair_frontier_public.py`, together with
  `tests/test_pie_repair_frontier_compact.py`, cover the paper helpers,
  public entry points, and compact verification.

After materializing the pinned DeepSeek-Coder snapshot, PIE code revision, and
247 MB insertion file described in `REPRODUCE.md`, use the three
`*_public.py` entry points in prepare, run, and analyze order. The public
protocol binding preserves the reported evidence identity while a fresh run
creates its own receipt chain.

## Retained result

No tested budget passes both gates. The 10%--70% paths remain faster than PF at
H=64 but fail sequence quality. At 90%, the mean top-1-loss bound enters the
one-point margin, while greedy EM64 remains 65% and PF is faster. See
`audits/A12_pie_repair_frontier/README.md` for the claim-level summary and
`results/a12/pie_repair_frontier_v1/analysis/` for the retained tables.
