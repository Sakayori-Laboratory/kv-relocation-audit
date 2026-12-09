# A6 public protocol summary: fixed-query K/V interaction

This summary records the scientific contract for the fixed-query diagnostic.

## Question and scope

The diagnostic uses all 90 SmolLM2 primary cases, all 24 layers, and all 32
heads. It was designed after the component asymmetry was known, but before its
own model execution. No preceding factorial outcome selected a layer, head,
case, or metric. It is a same-case mechanistic diagnostic, not an independent
replication, model path, repair, or performance experiment.

At the common copied-span boundary it evaluates two anchors: the
recipient-prefix gold query and the natural raw query. Within each anchor the
query, causal mask, prefix/current state, and boundary K/V are fixed while the
mapped-span K/V cell is varied over gold/gold, raw-K/gold-V,
gold-K/raw-V, and raw/raw. This separates the realized K-gating, V-injection,
and interaction terms under that fixed query.

## Measurements and inference

For each anchor, layer, and head, the audit retains privacy-safe attention-mass,
JS, output-energy, K-effect, V-effect, interaction, and state-error scalars.
Cases, not layers or heads, are the independent units. Ten thousand
content-stratified bootstrap draws summarize the primary gold-query effects;
separate 24-way max-T families describe layer profiles. The one-percent
normalized-JS threshold is only a near-gold descriptor. Raw-query results are
secondary, and neither anchor supports intrinsic sensitivity or rollout-cause
claims.

## Retained evidence

The compact manifest/completion/shard hash chain and final aggregate analysis
and layer table are retained under `results/raw/remote/e7/` and `results/e7/`.
