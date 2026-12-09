# Formal SDPA robustness protocol

## Status

This protocol is prepared for the formal optimized-backend robustness point.
Execution remains disabled until the main audit writes `FORMAL_FREEZE.json`
and replaces the runner's explicit protocol-hash placeholder.  The freeze
receipt must bind this protocol, the runner, the analyzer, and their formal
tests.  The prior eligibility stage has passed; its immutable receipt SHA-256 is
`488a3764be339c8a68e58f06a8a5a7f1e42b9829ab3abc916b54f95e2feceec9`.

The formal stage asks whether the eager-backend task boundary changes when PF
and TX-B1 both use the already qualified HF SDPA implementation.  It is a
backend-scoped robustness point.  It is not a claim about FlashAttention-2,
CUDA Graphs, batching, or production serving stacks.

## Freeze and pre-run gates

Before any CUDA or model work, the runner must verify a canonical
`sdpa-formal-freeze-v1` receipt with `status="frozen"`, the embedded SHA-256 of
this protocol, and a `bound_sha256` mapping for `formal_protocol`,
`formal_runner`, `formal_analyzer`, and `formal_tests`.  The runner is
intentionally ineligible while its protocol digest is a placeholder.

The runner then requires byte-identical eligibility-bound copies of the A3
sample manifest, dataset and model manifests, eligibility driver and protocol,
E1/E4 dependencies, and cache/RoPE helpers.  It also requires the same Python,
PyTorch, CUDA runtime, Transformers version, SDPA flags, host, visible-device
contract, physical GPU UUID/name/memory size, BF16 setting, and disabled TF32
state recorded by eligibility.  Any mismatch stops the run; no fallback is
allowed.

## Frozen population and execution

- the 90 frozen A3 `primary_n2048_l512` WikiText-2 cases, 30 for each content
  seed 11, 23, and 47;
- the exact A3 sample manifest, tokenizer, dataset, token hashes, and source
  address 128;
- SmolLM2-1.7B revision
  `effd688a12921b4cc83e3312b6feb579f70f9c71`;
- BF16, batch size one, `attn_implementation="sdpa"`, TF32 off;
- `torch.compile` and CUDA Graph capture off for both methods;
- one guarded process on physical GPU 1, exposed alone as `cuda:0`;
- ordinary dense HF `DynamicCache` for both methods;
- target-prefix PF and raw TX-B1 semantics unchanged from A3;
- a fixed 64-token greedy continuation that ignores EOS.

Input prefill remains separately measured and receives no credit in the replay
or task comparison.  Replay time includes all cache materialization owned by
the method.  PF therefore includes prefix-cache clone plus the 512-token
target-prefix chunk forward.  TX-B1 includes RoPE coefficients, 511-token key
remapping/value copying, prefix-cache clone, cache concatenation, and the
boundary-token forward.  Task time adds the same 64-token greedy continuation
to each replay path.  These are the same cache-inclusive estimands used by A3.

## Schedule

The method-order seed is fixed to `20260721`.

Before any measured case, the frozen A3 warm-up sample receives ten complete
paired warm-up blocks.  The first method alternates between PF and TX-B1.

Every formal case receives three paired timing repeats.  A fixed seed assigns
exactly 45 cases PF-first and 45 TX-B1-first.  If a case has base order `A>B`,
its three repeat orders are `A>B`, `B>A`, and `A>B`.  Across all 270 paired
repeats, each method runs first 135 times.  The complete schedule is written to
the run manifest before model loading and cannot be changed after observing a
timing.

Each timed repeat retains only an output cache-length control and the SHA-256
of its 64 generated token IDs.  Timing-path hashes must be identical across
the three repeats and must equal the independently recomputed quality-path
greedy hash.  No token IDs or decoded text are stored.

## Raw evidence

The runner writes:

1. one append-only `run_manifest.json` binding the plan, environment contract,
   source hashes, and eligibility receipt;
2. one append-only `cases.jsonl` line per completed case;
3. one append-only `completion_receipt.json` after all 90 lines validate.

Each case line records all three repeats for both methods, including complete
named CUDA phase times, CUDA task time, host time, peak memory, replay time,
method order, output-cache length, and generated-sequence hash.  It also
records the untimed quality audit used by A3: token-level correctness/NLL,
KL/JS/TV, top-1 agreement, and PF-relative greedy EM64.

Existing JSONL content is never rewritten or truncated.  Resume is allowed
only when existing lines form an exact prefix of the frozen plan and every
line passes its canonical hash and identity controls.  A malformed tail
requires a new versioned output directory.

## Analysis

The bootstrap seed is fixed to `20260721` and the resample count to 10,000.

For each case and method, the arithmetic mean of its three repeats is the
case-level latency estimate.  The headline ratios are ratios of the 90
case-level means:

`mean(PF time) / mean(TX-B1 time)`.

Replay and task ratios are reported separately.  All 90 casewise PF/TX ratios
are retained, together with their median, range, and 5th/95th percentiles.
Complete phase summaries use the case mean of each phase before aggregation.

Uncertainty uses 10,000 case-cluster bootstrap resamples, independently within
the three content-seed strata.  The same resample indices are used for PF/TX
means, ratios, paired differences, and quality metrics.  Continuation tokens
within a case are never treated as independent observations.

The headline and gate estimands use CUDA-event time.  Host-wall measurements
are secondary diagnostics and cannot replace a failed CUDA-event gate.  The
analysis reports:

- cache-inclusive replay and H=64 task ratio-of-means with 95% bootstrap CIs;
- paired PF-minus-TX replay/task time and CIs;
- all named CUDA phase summaries;
- PF and TX corpus top-1, NLL, KL/JS/TV, immediate agreement, greedy token
  agreement, and EM64;
- repeat-order balance and within-case repeat dispersion;
- a joint contract decision using the existing one-point quality margin,
  0.99 immediate agreement, 0.95 EM64, and a positive lower CI for task-time
  savings.

No post-outcome alternate latency statistic or backend is permitted.  A
latency result may only be described as an SDPA/Blackwell/batch-one robustness
point; the recipient-prefix quality result remains the primary scientific
claim.
