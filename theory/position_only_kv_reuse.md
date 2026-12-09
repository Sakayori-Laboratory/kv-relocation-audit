# Minimal counterexample: RoPE correction does not remove prefix dependence

## Claim under test

For the same token copied from source position `a` to target position `p`, applying

`K_mapped = R(p) R(a)^(-1) K_source`, `V_mapped = V_source`

is claimed to make arbitrary source KV exactly usable at the target.

## Algebraic obstruction

At layer `l`, write the pre-RoPE key and value as

`k_bar_l(i) = W_K,l norm(h_(l-1)(i))`

`v_l(i) = W_V,l norm(h_(l-1)(i))`.

The cached post-RoPE key is `k_l(i) = R(i) k_bar_l(i)`. Position remapping gives

`R(p) R(a)^(-1) k_l(a) = R(p) k_bar_l(a)`.

The gold target key is `R(p) k_bar_l(p)`. Therefore the mapping is exact only if
`W_K,l norm(h_(l-1)(a)) = W_K,l norm(h_(l-1)(p))`. The analogous value condition is
`W_V,l norm(h_(l-1)(a)) = W_V,l norm(h_(l-1)(p))`. RoPE can change neither condition.

For a pure-RoPE decoder, the first attention layer may satisfy these equalities for the same token because its input is a positionless token embedding. After that layer, however, causal attention has mixed each token's preceding prefix into its residual stream. Different prefixes generally give different deeper-layer keys and values.

## Numerical witness

The executable witness is a deterministic, float64, two-layer causal Transformer with RMSNorm, residual connections and RoPE. It processes `A X B X Y`, maps the KV of the first `X` at position 1 to the second `X` at position 3, and compares against a full target-prefix recomputation.

The first-layer mapping is exact to floating-point precision, which checks that the RoPE mapping itself is implemented correctly. The second layer has large key and value errors because the two occurrences of `X` saw different prefixes. Replacing the target cache with the mapped source cache also changes continuation logits. Thus this is a counterexample to the universal claim, not evidence that every transplant must fail.

Run:

```bash
python3 theory/rope_prefix_counterexample.py \
  --output results/raw/stage1/rope_prefix_counterexample.json
```

The script contains assertions for the gold full-vs-incremental check, the exact first-layer control, and the failing second-layer/continuation conditions.

## Exactness conditions exposed by the counterexample

Position-only transplant can be exact only under stronger conditions, such as equality of the source and target projected residual states at every reused layer. Identical token IDs and a corrected logical position are insufficient. Equality can occur in degenerate weights, prefix-independent layers, or genuinely identical effective prefixes, but these are additional conditions to test—not consequences of RoPE.

There is also an execution gap: KV alone does not provide the final hidden state/logits at the end of a skipped span. Reusing the source final hidden state is likewise prefix-sensitive; otherwise an additional forward computation or a changed decoding semantics is required before selecting the first token after the span.
