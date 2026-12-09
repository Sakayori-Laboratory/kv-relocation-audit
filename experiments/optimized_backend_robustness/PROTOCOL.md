# Matched HF-SDPA robustness audit

This directory contains the separately frozen optimized-backend robustness
point. It does not modify or reinterpret any frozen A3 artifact. The only
candidate backend is Hugging Face `sdpa` under the pinned PyTorch and
Transformers environment. No other backend is eligible for this stage.
The eligibility protocol was frozen on 2026-07-21 before its timing outcome.

The first stage is a dispatch and correctness eligibility test. It records no
latency result. It profiles the frozen A3 warm-up cell at
`N=2048`, `L=512` and checks three model calls:

- PF replay: query length 512 with 2,048 cached positions;
- TX-B1 boundary: query length 1 with 2,559 cached positions;
- one post-span decode step: query length 1 with 2,560 cached positions.

The receipt records the actual PyTorch operators, CUDA kernel keys, and SDPA
mask signatures.  Formal timing is permitted only when the PF call contains a
non-math fused scaled-attention operator and every endpoint/cache control
passes.  Failure produces `STOP`; the script never tries a second backend.

## Public reproduction

Validate the retained A10 evidence from the repository root:

```bash
python3 scripts/validate_public_artifact.py --root .
```

The validator checks the public dispatch summary, completion receipt, final
analysis, public per-case scientific projection, compact reanalysis,
casewise timing ratios, and their bound digests.

The author-side `cases.jsonl` and `run_manifest.json` are intentionally not in
this release because they contain machine-local runtime provenance.
They are replaced by
`results/optimized_backend_robustness/sdpa_formal_v1/public_case_rows.jsonl`.
Its 90 digest-protected rows retain the continuation-quality scalars, paired
timing and memory scalars, and phase means used by the paper, but omit host
names, GPU UUIDs and ordinals, timestamps, token hashes, and sample IDs. The
projection code is `project_public_cases.py`; user-side analysis uses
only the compact rows:

```bash
python3 experiments/optimized_backend_robustness/reanalyze_public_cases.py \
  --output runs/a10/compact_reanalysis.json
```

That command repeats the frozen stratified 10,000-resample bootstrap and
recomputes the primary quality and speed gates, ratio-of-means confidence
intervals, phase breakdown, and cell-specific parity sensitivity. It also
compares the paper-facing aggregate sections enumerated in its
`retained_analysis_check` with `analysis/analysis.json` and exits nonzero if
any section differs. No model forward is required.

The formal protocol and freeze record are retained for method inspection and
record the original device ordinal as part of the evidence chain; that ordinal
is not a public hardware requirement. The complete paper path is included:

- `profile_sdpa_eligibility.py` checks dispatch and endpoint eligibility;
- `prepare_public_freeze.py` creates a fresh machine-local formal freeze;
- `run_sdpa_robustness.py` executes the paired formal measurement;
- `analyze_sdpa_robustness.py` produces the reported statistics;
- `project_public_cases.py` and `reanalyze_public_cases.py` provide the
  public CPU-only per-case reanalysis path; and
- the corresponding tests are under
  `tests/optimized_backend_robustness/`.

After materializing the pinned model and natural-text manifest, run each entry
point with `--help` for its paths and then execute the stages in the order
above. A fresh run must use an idle local CUDA device and creates a new
machine-local receipt chain. It does not depend on an omitted private runner or
machine record.

The reported stage used no `torch.compile`, CUDA Graph, FlashAttention-2
package, batching, or alternative cache representation.

## Interpreting the receipt

- `ELIGIBLE_FOR_FORMAL_SDPA_ROBUSTNESS` allows the separately frozen formal
  timing audit to run.
- `STOP_NO_FUSED_PF_DISPATCH` means that `sdpa` did not provide the required
  fused PF operator for the offset-causal replay shape.
- `STOP_CONTROL_FAILURE` means that a model/cache/mask control failed.
- `STOP_RUNTIME_ERROR` records an execution failure.

A passing eligibility receipt confirms symmetric backend selection and the
intended optimized PF operator family. Speed remains an outcome of the formal
robustness stage.

## Formal robustness stage

After the eligibility receipt passed, a separate formal stage was prepared.
This release retains:

- final protocol source: `FORMAL_PROTOCOL.md`;
- freeze receipt: `FORMAL_FREEZE.json`;
- public dispatch and completion summaries;
- final aggregate analysis and casewise timing ratios.
- public scientific case rows and their independently regenerated
  aggregate analysis.

The formal run consumed only the frozen 90-case A3 primary population,
performed ten warm-up pairs and three paired timing repeats per case, and
wrote append-only JSONL plus a completion receipt. Exact timing reproduction
also requires the GPU family, framework build, tensor shapes, warm-up schedule,
and paired-repeat policy bound by the formal protocol. The public aggregate can
be verified without recreating that machine-local invocation.

## Formal result

The run completed all 90 frozen primary cases, with three paired timing
repeats per case and 135 method-first executions for each method. All endpoint
and generated-token hash controls passed. For ratios below, values below one
favor PF.

| Metric | PF | TX-B1 | PF/TX-B1 ratio, 95% CI |
|---|---:|---:|---:|
| Cache-inclusive replay CUDA time | 19.644 ms | 23.311 ms | 0.84267 [0.82859, 0.85684] |
| H=64 task CUDA time | 532.531 ms | 547.131 ms | 0.97332 [0.96505, 0.98170] |

The formal quality pass records PF top-1 accuracy of 99.913% and TX-B1
accuracy of 71.094%. The loss is 28.819 percentage points (95% CI
[27.013, 30.660]), immediate top-1 agreement is 54.44%, and PF-relative
greedy EM64 is 0/90. Neither the quality gate nor the task-speed gate passes.

The dispatch receipt verifies a fused non-math scaled-attention operator for
the PF replay shape. The formal point uses SmolLM2-1.7B, BF16, batch size one,
ordinary dense HF caches, and one NVIDIA RTX PRO 6000 Blackwell Max-Q
Workstation Edition GPU. Compile and CUDA Graph capture are disabled. The
result does not characterize production serving, batching, FlashAttention-2,
other GPUs, or a fused relocation implementation.

Canonical evidence:

- eligibility receipt SHA-256:
  `488a3764be339c8a68e58f06a8a5a7f1e42b9829ab3abc916b54f95e2feceec9`;
- public eligibility summary SHA-256:
  `7f2ed21ca7f77cbec9b7e4f0a6ddaeed5ba3807c773a425b7e83034f88463a89`;
- formal protocol SHA-256:
  `67fce4b1d5975008aaf68245bd4773fa4e014a62868106e4a73dbcf0c67e2c45`;
- formal freeze SHA-256:
  `2fe021b3aef397c3ab964d503185ab892078962812f7aeadd14b068d049a4273`;
- completion receipt SHA-256:
  `4512daf02f0c705187edc321e327483ccccf2784a07147ee816266ccb733d4bd`;
- analysis SHA-256:
  `916b6caaa3bad5ca391f75f90aa3e72b45b1cd4ac5ce046d47e4b103804eb430`;
- analysis receipt SHA-256:
  `3cb01107a14ba27219e3ece37d51624d5c25798c6c5c897b369c447680292979`;
- public case rows SHA-256:
  `b3a99537800f19d3eba71fb039c55d28184033aea2ce29233f014b508a9f0b05`;
- compact public reanalysis SHA-256:
  `e5dc9ef685ac78befe910016bd4135757a374aa0512954a0530658f744f91c3d`.

The retained completion receipt and analysis receipt record the closeout
checks used by the public validator.
