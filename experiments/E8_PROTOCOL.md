# E8 Protocol: Reachable Tail Recomputation after KV Relocation

**Protocol version:** `e8-reachable-tail-recompute-v1.0`  
**Design status:** designed after observing E5 and E6 outcomes; must be frozen
before any E8 model forward  
**Execution status at protocol creation:** no E8 model forward has been run

## 1. Question and scope

E5 and E6 used oracle cache interventions to localize failure. Those
interventions are not executable repairs: replacing selected cache cells with
recipient-prefix gold state can create a state that an ordinary model forward
would never produce. E8 asks the narrower operational question:

> After relocating the first `L-k` copied tokens, can forwarding the final `k`
> copied tokens as one reachable chunk recover enough continuation quality to
> retain an end-to-end latency advantage over full parallel replay?

E8 does not propose a selector, a learned correction, or a new KV format. The
source address is oracle-provided. It does not alter or reopen any E4--E7 gate.
Its only intervention is the number of copied suffix tokens recomputed by the
frozen base model.

## 2. Sequential provenance and outcome firewall

E8 is explicitly post-E5/E6 in design. The suffix budgets were chosen to make
the executable experiment comparable to E5's 5%, 15%, and 30% tail probes.
The E8 protocol, runner, analyzer, exact case plan, path order, greedy subset,
model/data revisions, and all decision rules must be hashed into a prepared
manifest before any E8 model forward. Preparing a manifest is CPU-only and
must not instantiate or load a model. A reportable run refuses to execute
without that exact manifest.

No E8 outcome may be inspected before the prepared manifest exists. Any
exploratory rerun or changed budget must use a new protocol version and output
root. E4--E7 artifacts are immutable inputs and must never be overwritten.

## 3. Frozen workload and model cell

- Model: `HuggingFaceTB/SmolLM2-1.7B`
- Model/tokenizer revision:
  `effd688a12921b4cc83e3312b6feb579f70f9c71`
- Weights: frozen BF16
- Attention implementation: eager
- Batch size: one
- Position encoding: the model's native default Llama-family RoPE
- Cache: dense Hugging Face `DynamicCache`; no sliding window
- Workload: the 90 immutable E4 WikiText-2 primary cases
- Dimensions: `N=2048`, `L=512`, fixed continuation `B=64`
- Content-seed strata: 11, 23, and 47, with 30 cases each
- Oracle source start: token 128 in the already-prefilled target prefix
- Shards: two, assigned by `global_index mod 2`

The E4 sample manifest and every selected E4 primary case are hash-bound. E8
uses the same outcome-independent 30-case greedy subset selected by E5: the
ten smallest `SHA256("e5-greedy-subset-v1|" + sample_id)` values in each
content-seed stratum.

## 4. Executable method

For one copied span `A` of length `L` and suffix-forward budget `k`:

1. Prefill the recipient prefix of length `N`.
2. Let `m = L-k`.
3. Copy source KV for the first `m` copied tokens and remap the cached
   post-RoPE keys from source positions to recipient positions `N ... N+m-1`.
   Values are copied without an explicit positional transform.
4. Append those `m` mapped positions to an independent clone of the recipient
   prefix cache.
5. In one ordinary causal model call, forward `A[m:L]`, exactly `k` tokens.
6. Use the returned logits and cache as the executable endpoint for the fixed
   64-token continuation.

The forwarded suffix attends to the approximate relocated history. It is
therefore a reachable suffix recomputation, not recipient-gold state repair.
It recomputes every layer and both K and V for each of the final `k` tokens.

## 5. Frozen path grid and endpoint gates

The ordered suffix budgets are:

```text
k = 1, 27, 78, 155, 512
```

E5 patched 26, 77, or 154 of the 511 mapped body positions while TX-B1 had
already forwarded the final boundary token. Consequently, the executable
budgets comparable to those probes are 27, 78, and 155 total forwarded copied
tokens.

Two endpoint correctness gates are mandatory for every case:

- `k=1` must exactly reproduce the frozen E4 TX-B1 teacher-forced Boolean
  correctness and distribution arrays, and must use the same execution
  semantics: map 511 tokens and forward the copied boundary token.
- `k=512` must exactly reproduce a fresh E4-style one-chunk PF endpoint under
  the same prefix. Its logits and every returned cache tensor must be exactly
  equal to the separately constructed PF reference in the pinned deterministic
  environment.

Failure of either endpoint invalidates E8; no scientific aggregation is
allowed.

## 6. Measurements

### 6.1 Quality

For all 90 cases and every `k`, save privacy-safe per-token arrays for the
fixed 64-token teacher-forced continuation:

- corpus top-1 correctness and NLL;
- PF-to-candidate KL, JS, total variation, and top-1 agreement;
- boundary next-token distribution metrics;
- the final copied token's K/V error against PF, per layer.

For the frozen 30-case subset, additionally run 64-token greedy continuation
and save only hashes plus candidate-vs-PF and candidate-vs-corpus Boolean
agreement arrays, including EM64 and first mismatch. No decoded text, corpus
text, prediction token IDs, or gold token IDs may enter a case artifact.

### 6.2 Timing and memory

Input prefill is timed and reported separately. After ten warmup invocations
per path and per GPU using the frozen E4 warmup case, each reportable case gets
one paired CUDA timing observation per path in an outcome-independent balanced
order. Timing includes:

- RoPE coefficient construction;
- source position mapping and value copying;
- recipient-prefix cache clone;
- DynamicCache append/materialization;
- the `k`-token suffix model forward;
- fixed 64-token greedy continuation.

Save CUDA and host task time, replay-only CUDA time, continuation time,
phase-level CUDA time, peak incremental allocated/reserved bytes, and an
analytical lower-bound work account. Cache construction used only to compute
quality is outside the timed operation. Input prefill is never credited to
replay speedup.

The work account uses `m=L-k`, charges KV mapping and materialization as work
linear in `m*d`, and charges the suffix model call using `k` query tokens
attending through `N+L` positions. One chunked forward is not constant work.

## 7. Frozen estimands and uncertainty

The unit of pairing is the case. Report point estimates and paired,
content-seed-stratified case-bootstrap 95% intervals with 10,000 resamples and
fixed seed `20260728`. The primary curve contains all five frozen paths.

For each `k`, report:

- PF-relative corpus top-1 loss in percentage points;
- PF-relative greedy EM64 and token agreement on the fixed subset;
- median replay latency and median task-completion latency;
- paired PF-minus-candidate task latency and PF/candidate task speed ratio;
- peak memory;
- the joint quality--speed Pareto status.

Use simultaneous max-T 95% intervals across the five paths for accuracy loss
and paired task-latency difference. Pointwise percentile intervals may be
shown as secondary summaries. No outcome-dependent path pruning is allowed.

## 8. Frozen decision rule

A non-PF path (`k < 512`) passes the quality gate only if all are true:

1. its PF-relative corpus top-1 loss is at most one percentage point;
2. the simultaneous 95% upper bound on that loss is at most one percentage
   point;
3. greedy PF-relative EM64 is at least 95% on the frozen 30-case subset.

It passes the speed gate only if both are true:

1. mean paired `PF task ms - candidate task ms` is positive and its
   simultaneous 95% lower bound is above zero;
2. the paired bootstrap 95% lower bound for `PF task ms / candidate task ms`
   is above one.

Call a **reachable quality--speed interval** present only if at least one
`k<512` passes both gates. Select no preferred `k` post hoc; report the complete
Pareto set. If no non-PF path passes both gates, E8 is a NO-GO for reachable
tail recomputation in this frozen cell. This decision cannot be generalized
to other models, backends, context lengths, or workloads.

## 9. Validity, safety, and claim limits

- Bounds-check `k`, source indices, recipient positions, and final cache length.
- Reject bools where integer budgets are expected.
- Cache inputs must remain unmodified across paths.
- A fresh cache clone is required for every timed or quality path.
- Resume only from case artifacts whose complete identity, fingerprint,
  endpoint gates, privacy schema, and token hashes validate.
- A GPU guard must confirm that the selected physical GPU has no pre-existing
  compute process before reportable execution.

Allowed claim if supported: executable suffix recomputation has or lacks a
quality--speed interval in this frozen copied-output cell.

Forbidden claims include: oracle E5/E6 state fractions equal executable
recomputation cost; tail recomputation is an intrinsic repair; any result is
lossless; copying is O(1); the method improves input TTFT; or one backend's
timing establishes deployment performance.

