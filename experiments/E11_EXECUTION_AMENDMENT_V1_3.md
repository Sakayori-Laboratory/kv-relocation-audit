# A9 public protocol summary: continuation horizon

This public summary records the final scientific contract for the
continuation-horizon audit. It omits machine-specific execution administration
while retaining the workload, paths, estimands, uncertainty procedure, and
claim boundary used by the reported analysis.

## Question and scope

For one frozen copied-output cell, the audit measures how task latency,
continuation fidelity, and fallback headroom change at horizons
`H = {1, 4, 16, 64, 256}`. It does not change the earlier task decision,
propose a selector, or claim production-backend performance. Input prefill is
reported separately and is never credited to the candidate.

## Frozen cell

- `HuggingFaceTB/SmolLM2-1.7B`, revision
  `effd688a12921b4cc83e3312b6feb579f70f9c71`;
- frozen BF16 weights, batch size one, eager attention;
- all 90 immutable primary WikiText-2 cases, with 30 cases in each of three
  content-seed strata;
- `N=2048`, copied span `L=512`, and source start 128.

## Paths and timing

The frozen path set is:

1. `pf`: target-prefix parallel prefill of all copied tokens;
2. `tx_b1`: rephase and copy source KV for the first `L-1` copied tokens,
   followed by one real boundary-token forward;
3. `ideal_b1`: an oracle ceiling supplied recipient-gold state through
   `L-1` outside the timer, followed by the same boundary forward.

Each path builds its endpoint once and greedily emits 256 tokens. CUDA events
record cumulative time after tokens 1, 4, 16, 64, and 256, so shorter horizons
are prefixes of the same trajectory. Timed work includes path-specific cache
preparation, the copied-span endpoint, token selection, and continuation model
calls. `ideal_b1` and analytical zero-work composites never enter the raw
relocation pass decision.

## Quality, inference, and decision

Through 64 tokens, fresh PF and TX-B1 reproduce the frozen primary quality
arrays and greedy agreement records. A second open-loop audit teacher-forces
the shared 256-token PF trajectory and records KL, JS, total variation, top-1
agreement, greedy exact match, token agreement, and first mismatch without
storing decoded text or token-ID arrays.

The independent unit is a complete case. The analysis uses 10,000
content-stratified paired bootstrap draws with seed `20260729`. Max-T
simultaneous 95% intervals cover five horizon-specific task-latency contrasts
and four horizon-specific corpus-accuracy losses. Raw TX-B1 passes quality at
`H<=64` only if mean loss and its simultaneous upper bound are at most one
percentage point and greedy exact match is at least 95%. It passes speed only
if both the paired PF-minus-TX mean and simultaneous lower bound are positive
and the speed-ratio lower bound exceeds one.

The final analysis uses a predeclared CUDA-event partition tolerance derived
from the documented event-time resolution. That tolerance changes only the
post-run partition identity check; it does not change model execution, raw
case values, statistics, thresholds, or interpretation.

## Retained evidence

- the final manifest, completion record, sanitized shard receipts, and all
  90 case artifacts under `results/raw/remote/e11/continuation_horizon_v1_4/`;
- the final aggregate analysis and horizon, fallback, and ceiling tables under
  `results/e11/continuation_horizon_v1_4_1/`.

