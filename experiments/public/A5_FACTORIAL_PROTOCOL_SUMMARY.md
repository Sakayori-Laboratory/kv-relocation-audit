# A5 public protocol summary: factorial composition audit

This summary records the scientific contract for the frozen factorial oracle
follow-up.

## Question and grid

After the marginal anatomy was observed, the follow-up asked whether its three
selected axes coordinatewise compose: tail positions, SmolLM2 layers 8--11,
and recipient-prefix values. It uses the same 90 SmolLM2 primary cases and the
same schedule-matched gold and raw anchors.

The complete `3 x 2 x 2` oracle grid crosses:

- token scope: all 511 mapped tokens, the final 5% (26 tokens), or the final
  15% (77 tokens);
- layer scope: all 24 layers or layers 8--11;
- component scope: both K/V or V only.

The raw control plus all 12 oracle cells are retained. The selected tiny cell
is the 5%-tail, layers-8--11, V-only intersection. No cell is selected or
removed after outcomes are observed.

## Inference and scope

The independent unit is a complete case. Ten thousand paired,
content-stratified bootstrap draws provide 12-condition max-T simultaneous
intervals for accuracy improvement and normalized recovery. Seven planned
contrasts use Holm correction; the marginal-product quantity is a diagnostic,
not an independence model. Because the axes were selected after the preceding
anatomy result and use the same cases, inference is conditional and is not
selection-adjusted confirmation. Oracle logical-state fraction is not an
achievable compute budget.

## Retained evidence

The final manifest, completion/shard evidence, all 90 atomic cases, aggregate
analysis, and complete path/contrast tables are retained under
`results/raw/remote/e6/`, `results/e6/`, and `results/secondary/e6_factorial_v1/`.
