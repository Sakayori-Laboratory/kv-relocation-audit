# A4 public protocol summary: marginal failure anatomy

This summary records the scientific contract for the frozen SmolLM2 oracle
intervention audit.

## Frozen cell and state construction

The audit uses the same 90 primary WikiText-2 cases as the task audit with
frozen `HuggingFaceTB/SmolLM2-1.7B`, BF16 eager execution, `N=2048`, copied
span `L=512`, and continuation 64. It constructs a schedule-matched recipient
gold state, raw rephased source K/V, and hybrid caches that replace specified
raw cells with recipient-prefix gold cells before the common boundary forward.

## Intervention grid

Every case contains 27 reported paths:

- four controls;
- front, center, tail, deterministic-random, and largest-state-error token
  masks at 5%, 15%, and 30% budgets;
- six disjoint four-layer K/V replacement blocks across the 24 layers;
- global gold-K/raw-V and raw-K/gold-V component probes.

Logical state fraction is a bookkeeping measure only; it is not a FLOP,
memory-traffic, or latency fraction. All gold-state hybrids are oracle causal
probes, not reachable repairs.

## Measurements and inference

The audit records boundary distributions, 64-token aligned continuation
accuracy and NLL, PF-relative metrics, greedy agreement on a fixed subset, and
per-layer K/V error. The independent unit is a complete case. Ten thousand
content-stratified bootstrap draws produce simultaneous max-T intervals over
the intervention family, and eight planned contrasts use Holm adjustment.
Interpretations distinguish marginal localization from executable sufficiency
and do not claim that the axes compose.

## Retained evidence

The final manifest, completion/shard evidence, atomic cases, analysis, and
path/contrast tables are retained under `results/raw/remote/e5/` and
`results/e5/`.
