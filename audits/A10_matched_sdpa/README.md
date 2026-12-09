# Audit A10: Matched HF-SDPA robustness

## Question

Does the measured task boundary change when PF and TX-B1 both use Hugging
Face SDPA with a verified fused non-math PF dispatch?

## Finding

In the frozen SmolLM2-1.7B, `N=2048`, `L=512`, `H=64`, BF16, batch-one cell,
PF is faster for both cache-inclusive replay and task completion. The
PF/TX-B1 ratio is `0.84267` for replay (95% CI `[0.82859, 0.85684]`) and
`0.97332` for the H=64 task (`[0.96505, 0.98170]`); values below one favor
PF. TX-B1 loses `28.819` top-1 accuracy points and has PF-relative greedy
EM64 `0/90`.

Claim: `C026` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Fresh-run freeze builder:
  `experiments/optimized_backend_robustness/prepare_public_freeze.py`.
- Eligibility profiler:
  `experiments/optimized_backend_robustness/profile_sdpa_eligibility.py`.
- Formal runner:
  `experiments/optimized_backend_robustness/run_sdpa_robustness.py`.
- Analyzer:
  `experiments/optimized_backend_robustness/analyze_sdpa_robustness.py`.
- Public case projection and CPU-only reanalysis:
  `experiments/optimized_backend_robustness/project_public_cases.py` and
  `experiments/optimized_backend_robustness/reanalyze_public_cases.py`.
- Tests:
  `tests/optimized_backend_robustness/test_profile_sdpa_eligibility.py` and
  `tests/optimized_backend_robustness/test_formal_sdpa_robustness.py`, plus
  `tests/optimized_backend_robustness/test_public_reanalysis.py`.

This release omits the machine-bound formal case stream and manifest.
It retains a digest-protected 90-row scientific projection and a compact
reanalysis that exactly regenerates the paper-facing aggregate statistics,
gates, and phase breakdown without a model forward.

## Canonical evidence

- `experiments/optimized_backend_robustness/FORMAL_PROTOCOL.md`;
- `experiments/optimized_backend_robustness/FORMAL_FREEZE.json`;
- `results/optimized_backend_robustness/sdpa_eligibility_v1/public_summary.json`
  (binds the private-machine receipt SHA without carrying host or GPU UUID);
- `results/optimized_backend_robustness/sdpa_formal_v1/completion_receipt.json`;
- `results/optimized_backend_robustness/sdpa_formal_v1/analysis/analysis.json`;
- `results/optimized_backend_robustness/sdpa_formal_v1/analysis/analysis_receipt.json`;
- `results/optimized_backend_robustness/sdpa_formal_v1/public_case_rows.jsonl`;
- `results/optimized_backend_robustness/sdpa_formal_v1/analysis/public_reanalysis.json`.

## Compatibility paths

The formal protocol, freeze record, public dispatch summary, and result
namespace retain `optimized_backend_robustness` and `sdpa_formal_v1`. Audit A10
adds a semantic navigation label without renaming those evidence paths.

## Scope

The measurement covers one SmolLM2 checkpoint on one NVIDIA RTX PRO 6000
Blackwell Max-Q Workstation Edition GPU. It uses HF SDPA, BF16, batch size one,
ordinary dense caches, and no compile or CUDA Graph capture. It does not cover
production serving, batching, FlashAttention-2, other model/hardware cells, or
a fused relocation kernel.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
```

This command verifies the retained public result and receipt chain. The frozen
protocol records the original device binding for evidence provenance; it is
not a requirement that a user use the same physical device ordinal. The
profiler, runner, analyzer, and tests are included and use a configurable
visible device in this release. Exact fresh timing requires a new
machine-local invocation on an idle compatible GPU and creates a new receipt
chain.
