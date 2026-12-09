# A8 public protocol summary: Qwen depth sweep

This public summary records the scientific contract used for the
Qwen depth follow-up. It omits machine-specific execution administration while
leaving the model, case, intervention, statistical, and claim boundaries
unchanged.

## Question and scope

The audit asks whether the weak recovery of the initially mapped Qwen layers
9--13 reflects an absent depth concentration or a high-recovery block at a
different depth. It is an oracle state-intervention study, not a selective
recomputation method and not a latency experiment. The follow-up was designed
after the layers 9--13 result was known and was frozen before its own model
forwards.

## Frozen models and cases

- `Qwen/Qwen2.5-1.5B`, revision
  `8faed761d45a263340a0528343f099c05c9a4323`;
- `Qwen/Qwen2.5-7B-Instruct`, revision
  `a09a35458c702b33eeacc393d103063234e8bc28`;
- frozen BF16 weights, batch size one, eager attention, no training;
- the same ordered 90-case Qwen-native WikiText-2 cohort for both models;
- `N=2048`, copied span `L=512`, continuation `B=64`, and source start 128.

## Frozen intervention grid

For every case, the schedule-matched gold path forwards the first 511 copied
tokens under the recipient prefix and then forwards the boundary token. The
raw path rephases and appends source K/V for those 511 positions before the
same boundary forward. Six oracle paths replace both K and V for all mapped
positions in one disjoint Qwen layer block:

| Block | Layers |
|---|---:|
| 1 | 0--4 |
| 2 | 5--8 |
| 3 | 9--13 |
| 4 | 14--18 |
| 5 | 19--22 |
| 6 | 23--27 |

All six blocks are reported. Logical state fraction is not interpreted as a
FLOP, memory-traffic, or latency fraction.

## Measurements and inference

The audit records boundary distribution differences, per-layer boundary K/V
error, 64-token teacher-forced accuracy and NLL, PF-relative continuation
metrics, and exact intervention sizes. Cases are clustered within the three
30-case content-seed strata. The analysis uses 10,000 stratified bootstrap
draws with seed `20260730`, one 12-condition max-T family across the two models
and six blocks, and ten jointly Holm-adjusted non-middle-versus-middle
contrasts.

A block meets the frozen recovery rule only when its recovery estimate is at
least 0.50, its simultaneous lower bound is at least 0.25, and its accuracy
improvement is positive in all three strata. This is an oracle recovery label;
it does not establish state equivalence, a deployable repair, or speed benefit.

## Retained evidence

- raw manifests and compact completion/shard hash chains under
  `results/raw/remote/e10/`;
- final per-model analyses under `results/e10/qwen1p5b_layer_sweep_v1_1_2/`
  and `results/e10/qwen7b_layer_sweep_v1_1_2/`;
- the joint analysis under `results/e10/qwen_layer_sweep_v1_1_2/`.

