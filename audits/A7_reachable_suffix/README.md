# Audit A7: Reachable suffix recomputation

## Question

Can ordinary forwarding of a contiguous copied-span suffix turn the oracle
tail pattern into a joint quality--speed pass?

## Finding

No non-full-prefill budget in the frozen `k = 1, 27, 78, 155, 512` grid passes
both gates. At approximately 5%, 15%, and 30% position budgets, reachable
suffix forwarding recovers `29.1%`, `66.6%`, and `87.3%` of the raw-to-gold
gap, below the matched oracle tail recoveries of `67.7%`, `91.4%`, and `97.3%`.
The result applies to this contiguous-suffix path, not all selective
recomputation.

Claim: `C022` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runner: `experiments/e8_reachable_tail_replay.py`.
- Analyzer: `experiments/e8_analyze.py`.
- Tests: `tests/test_e8_analyze.py` and
  `tests/test_e8_reachable_tail_replay.py`.

## Canonical evidence

- `results/e8/reachable_tail_v1/analysis.json`;
- `results/e8/reachable_tail_v1/path_rows.csv`;
- the complete retained raw suite and endpoint receipts under `results/raw/`.

## Compatibility paths

The immutable reachable-suffix protocol and result suite retain the `E8`/`e8`
family. The protocol, runner, analyzer, and tests are included. A fresh run
creates new machine-local provenance rather than depending on a private
historical receipt.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 -m pytest -q tests/test_e8_analyze.py
```
