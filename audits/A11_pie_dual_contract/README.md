# Audit A11: PIE dual-contract alignment

## Question

Can a PIE-style path pass the released line-level quality and cache-update
contract yet fail an endpoint-complete recipient-prefix continuation contract
on the same cases?

## Finding

Yes. On 180 frozen cases from the released Python insertion setting, the
released contract passes: PF/PIE line EM is `18.89%/19.44%`, edit similarity is
`61.93/62.44`, and the PF/PIE update ratio is `5.540x` (95% CI
`[4.931, 6.222]`). The standard-boundary PIE-B1 path retains an H=64 speed
ratio of `1.117x`, but its simultaneous top-1-loss upper bound is `1.144`
points and greedy EM64 is `58.33%`. A reachable path that forwards the final
30% of the unchanged suffix reaches `1.085x`, a mean loss of `0.833` points,
an upper bound of `1.097` points, and EM64 `61.67%`; it also fails the quality
and joint gates.

Claims: `C027--C029` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Preprocessing and manifest construction:
  `experiments/pie_dual_contract/prepare_manifest.py` and the portable
  `prepare_manifest_public.py` entry point.
- Runner: `experiments/pie_dual_contract/run.py`, invoked for a new
  run through `run_public.py`.
- Analyzer: `experiments/pie_dual_contract/analyze.py`, invoked for fresh
  outputs through `analyze_public.py`.
- Compact no-forward reanalysis:
  `experiments/pie_dual_contract/verify_compact_results.py`.
- Tests: `tests/pie_dual_contract/test_a11_pure_helpers.py` and
  `tests/pie_dual_contract/test_public_manifest_entry.py`, plus
  `tests/pie_dual_contract/test_a11_compact_reanalysis.py`.

These are the complete paper-bearing A11 code paths. They consume the pinned
public PIE insertion file and model snapshot described in `REPRODUCE.md`; they
do not require a private runner or an omitted internal protocol.

## Canonical evidence

- `experiments/pie_dual_contract/PUBLIC_PROTOCOL_SUMMARY.json`;
- `experiments/pie_dual_contract/PUBLIC_EVIDENCE_SUMMARY.json`;
- `results/a11/pie_dual_contract_v1_1/analysis/analysis-final.json`;
- `results/a11/pie_dual_contract_v1_1/analysis/public-case-rows.jsonl`.

The two public summaries and final analysis bind the canonical protocol and
manifest identities, the frozen case-selection digest, the schedule-matched
quality amendment, and the control, Stage 2, and suffix30 receipt SHA-256
values. Machine-bound canonical execution records are not redistributed.

## Provenance

Version 1.0 stopped after controls and ran zero formal cases because its
one-chunk and split-schedule PF quality anchors were not numerically identical.
Amendment 001 was frozen before any formal forward. Version 1.1 kept one-chunk
PF for timing and used path-specific schedule-matched PF quality references;
all 12 controls passed before the 180-case run. The suffix30 stage was executed
only after the released-contract Stage 2 gate passed.

## Compatibility paths

The retained result files keep the historical
`experiments/pie_dual_contract` and `results/a11/pie_dual_contract_v1_1`
names. Audit A11 is a semantic navigation label.

## Scope

This is a PIE-style reproduction on the authors' released insertion
protocol/data and the pinned DeepSeek-Coder-1.3B snapshot. The public PIE
repository does not contain every paper experiment or baseline, so this audit
does not claim a full PIE-paper reproduction or refutation. The result
separates two evaluation contracts in one light-edit geometry; it does not
generalize to all editing workloads, models, backends, or corrected reuse
methods.

## Verify

Verify the reported aggregate and its bound evidence chain:

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 -m pytest -q \
  tests/pie_dual_contract/test_a11_pure_helpers.py \
  tests/pie_dual_contract/test_public_manifest_entry.py
python3 experiments/pie_dual_contract/prepare_manifest_public.py --help
python3 experiments/pie_dual_contract/run_public.py --help
python3 experiments/pie_dual_contract/analyze_public.py --help
python3 experiments/pie_dual_contract/verify_compact_results.py verify \
  --rows results/a11/pie_dual_contract_v1_1/analysis/public-case-rows.jsonl \
  --analysis results/a11/pie_dual_contract_v1_1/analysis/analysis-final.json
```

The 540 compact rows contain only the three reported candidate paths at the
four reported horizons. They omit machine receipts, timestamps, GPU
identifiers, token hashes, and administrative protocol fields. The compact
verifier independently recomputes the released-contract statistics, all
reported trajectory means, simultaneous bounds, and quality/speed/joint
gates. `PUBLIC_PROTOCOL_SUMMARY.json`, `PUBLIC_EVIDENCE_SUMMARY.json`, the
final analyses, casewise tables, and receipt digests additionally preserve the
reported evidence chain. The public adapters reconstruct a
fresh manifest from the hash-pinned public inputs and call the included
paper-bearing runner and analyzer without relying on an omitted execution
record. Exact commands and stage order are in `REPRODUCE.md`.
