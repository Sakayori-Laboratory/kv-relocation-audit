# A3/A4 public protocol summary: Qwen quality replications

This summary records the scientific contract for the two frozen Qwen
quality-only replications.

## Models and workload

- `Qwen/Qwen2.5-1.5B`, revision
  `8faed761d45a263340a0528343f099c05c9a4323`;
- `Qwen/Qwen2.5-7B-Instruct`, revision
  `a09a35458c702b33eeacc393d103063234e8bc28`;
- frozen BF16 weights, batch size one, eager attention, no training or
  quantization;
- one Qwen-native WikiText-2 tokenization and deterministic 90-case cohort,
  with 30 cases for each content seed;
- `N=2048`, copied span `L=512`, continuation 64, and source start 128.

The two checkpoints reconstruct the same Qwen token stream and use identical
case identities. Comparisons with the SmolLM2 cohort are distribution-matched,
not paired same-token comparisons.

## Paths and decision scope

Each model runs four correctness/control paths and eight oracle intervention
paths. The controls include target-prefix PF, a schedule-matched split PF
anchor, raw TX-B1, and a boundary-cache check. Interventions cover fixed tail
budgets, matched front and largest-state-error masks, the initially mapped
proportional layer block, and the two global K/V component probes. Gold-state
hybrids are causal diagnostics rather than executable repair paths.

The runs report 64-token teacher-forced accuracy, PF-relative distribution
metrics, greedy agreement, per-layer K/V error, intervention recovery, and the
predeclared cross-model contrasts. They make no timing claim. A raw path passes
quality only when its loss and simultaneous upper bound remain within one
percentage point and greedy agreement reaches 95%.

## Retained evidence

The final manifests, completion/shard evidence, atomic cases, and aggregate
analyses are retained under `results/raw/remote/e5b/`,
`results/raw/remote/e4c_e5c/`, `results/e5b/`, and `results/e4c_e5c/`.
