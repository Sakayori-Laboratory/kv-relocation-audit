# Results Index

This page is a public index of the evidence reported in **Position Is
Not Context: A Resume Contract and Failure Anatomy for KV Relocation**. Exact
statistics, uncertainty intervals, source paths, and SHA-256 digests are bound
in `results/claims_evidence.csv`. The semantic A1--A12 navigation is in
`audits/README.md`.

## Evaluated contract

The paper studies a copied-output resume path in which source-span keys are
rephased, values are copied, and one causal boundary token is forwarded to
produce post-copy logits. The paper calls this path **Reloc+1**; historical
experiment files call it **TX-B1**. Its reference is one target-prefix parallel
prefill (**PF**) over the known span.

The contract separates three obligations:

1. the copied token sequence or address is correct;
2. the resulting cache is valid under the recipient causal prefix; and
3. the path exposes a usable post-span endpoint and is timed over the declared
   continuation.

Oracle cache hybrids in A4--A8 are causal diagnostics. They are not timed
repair methods. The reachable candidates use ordinary full-layer suffix
forwarding and are reported separately.

## Main task-level findings

| Frozen cell | PF-minus-Reloc+1 continuation loss | PF-relative greedy EM64 |
|---|---:|---:|
| SmolLM2-1.7B, natural text | 28.78 percentage points | 0/90 |
| Qwen2.5-1.5B, natural text | 4.53 percentage points | 2/90 |
| Qwen2.5-7B-Instruct, natural text | 6.01 percentage points | 1/90 |
| SmolLM2-1.7B, code-diff transfer | 7.45 percentage points | 0/30 |

These rows support a scoped semantic rejection of uncorrected relocation in
the tested cells. They do not establish a universal impossibility theorem or a
failure rate for other models and tasks.

The continuation-horizon audit finds measured task-time advantages at the two
shortest horizons, where sequence quality already fails. From 16 tokens onward
the simultaneous speed interval includes parity, and no measured horizon
jointly passes the frozen quality and latency criteria. In the separately
frozen Hugging Face SDPA robustness cell, PF/Reloc+1 is 0.843 for replay and
0.973 for the 64-token task, so PF is faster in both scopes; the 28.82-point
quality loss and 0/90 EM64 remain. This is one framework-matched cell without a
fused relocation kernel, not a production-serving bound.

## Evaluation-contract alignment

A11 evaluates a released PIE-style insertion path on the same DeepSeek-Coder
checkpoint and 180 frozen cases under two contracts. The released first-line
quality and cache-update contract passes, including a 5.540x update-time ratio.
Under the endpoint-complete 64-token contract, PIE-B1 and a 30% suffix-forward
candidate remain faster but fail the frozen continuation-quality criteria.

A12 prospectively evaluates five contiguous suffix budgets on 180 held-out PIE
cases. The 10%--70% paths retain a task-time advantage and fail sequence
quality. At 90%, token-average loss enters the one-point margin, while EM64 is
65.0% and PF is faster at a 0.991 ratio. No tested A12 path passes both sides of
the contract. This conclusion is limited to the named model, insertion setting,
budgets, horizons, and backend.

## Failure anatomy and reachable consequence

The recipient-state interventions show recurring tail-over-front and V-over-K
directions across the three tested checkpoints. The initially mapped depth
block does not transfer directly; a separately frozen Qwen sweep finds a later
high-recovery block at layers 14--18 in both tested Qwen checkpoints. The
complete factorial grid and fixed-query probe show that selected marginal
effects interact and cannot be treated as an independently composable repair.

On the primary SmolLM2 cell, recipient-prefix gold-state replacement closes
67.7%, 91.4%, and 97.3% of the raw-to-PF gap at approximately 5%, 15%, and 30%
position budgets. Ordinary contiguous suffix forwarding closes 29.1%, 66.6%,
and 87.3% at the matched budgets. The comparison establishes an
oracle-to-reachable recovery gap for this cell: oracle state fraction measures
causal sufficiency, not executable repair cost.

## Evidence entry points

- `audits/README.md`: A1--A12 paper-to-artifact navigation;
- `results/claims_evidence.csv`: 30 outward claims with statistics, confidence
  statements, canonical sources, hashes, and prohibited extrapolations;
- `results/derived/`: paper-facing tables and figure inputs;
- `results/raw/INDEX.csv`: immutable base-evidence index; and
- `scripts/validate_public_artifact.py`: standard-library integrity and claim
  validator for the compact archive.

## Scope boundary

The archive supports the raw Reloc+1/TX-B1 boundary, the named ordinary suffix
paths, and the oracle diagnostics reported in the paper and technical
supplement. It does not evaluate learned residual correction, independently
encoded blocks, noncontiguous recomputation, batching, graph capture, paged
serving, a fused relocation kernel, or every possible cross-prefix reuse
method. Model weights and source text are not redistributed.
