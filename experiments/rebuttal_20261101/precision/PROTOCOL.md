# Numerical precision on the PIE cases

English summary of the protocol `rebuttal-r1-precision-20261101-v1.1`.  The
protocol was fixed before any forward pass of this control.  The A11 results
were already known when it was written.  It replaces no earlier protocol, data
or decision, and it does not treat FP32 as exact arithmetic.

## Question and design

On the same DeepSeek-Coder-1.3B checkpoint and the same insertion cases as A11,
compare three paths:

- `P`: the target prefix recomputed in one pass (one-chunk PF);
- `G`: the body recomputed, then the last token forwarded separately (split PF);
- `C`: PIE relocation, then the last token forwarded separately (PIE+1, `pie_b1`).

Sixty of the 180 formal A11 cases are selected: the cases are sorted by
`SHA256("r1-precision-20261101:" + dataset_index)` and the first 60 are taken.
The rule uses no quality metric.  Three of the 12 A11 control cases are used as
controls: the shortest, the median and the longest prompt.  They do not overlap
the 60 formal cases.  The cases are reused from A11 and are not an independent
test set.

Both BF16 and FP32 are run.  BF16 loads the checkpoint as before.  FP32
initialises the model and its rotation tables natively in FP32, then rounds
every learned parameter to BF16 and stores it back in FP32, so both precisions
use the same parameter values.  The rotation tables keep their native FP32
values.  Each precision recomputes the source cache from the original tokens;
no BF16 cache is reused or converted.  TF32 and automatic mixed precision are
off, deterministic algorithms are on, and the PIE authors' eager implementation
is used.

## Controls and stopping rule

Each precision first runs the three control cases and checks that:

1. repeating `P`, `G` and `C` gives element-wise identical endpoint logits and
   key/value states;
2. no path modifies the source cache, lengths are correct, and all states are
   finite;
3. with the old input as the target, reusing the first N-1 source states and
   forwarding the boundary token gives the same result when repeated.  One-pass
   and split prefill of the old input may differ numerically; that difference
   is recorded and is not a pass condition.

Any failed repetition, non-finite value, modified source cache or wrong length
stops the run before the formal cases.  The formal cases run only after the
controls pass in both precisions.  The order is BF16 controls, FP32 controls,
BF16 formal, FP32 formal.  Before the first forward pass a fingerprint over all
parameters, encoded as BF16 values, confirms that every stage uses the same
weights.

## Metrics

For every case and precision the 64 greedy tokens of each path are stored.
For the pairs C-G, G-P and C-P the analysis reports EM at 1, 4, 16 and 64
tokens, token agreement and the first mismatch.

Distribution metrics (KL, JS, total variation, top-1 agreement) are computed
with all three paths fed the same token history: the greedy tokens of `G` at
that precision.  The FP32 run is also evaluated on the stored BF16 history of
`G`, so a comparison across precisions does not mix in a change of history.
Metrics are computed with FP32 log-softmax at both precisions.

## Statistics

The main quantities are mean total variation and top-1 disagreement on the
common BF16 history of `G`, and EM at 64 tokens of each path's own greedy
output.  Intervals come from 10,000 paired bootstrap resamples with seed
20261101.  The resampling unit is the original file (by file hash); all cases
of a drawn file are kept together.  The analysis reports case-weighted means,
pointwise 95% percentile intervals and the paired difference FP32 minus BF16.
The intervals are descriptive.  They add no gate and do not change the gates of
A11.  All 60 cases are reported.

## Execution

The run uses one GPU and checks before, after and for every case that no other
process uses it; one named background process of at most 2,048 MiB was
tolerated.  Wall time and peak memory are logged as resource information only.
The manifest is written before any forward pass of this control and binds the
protocol, the runner, the analyzer, the helper code, the A11 runner and
manifest, and the selected cases.  Outputs are created once and never
overwritten.

Version 1 of the manifest was prepared before the background-process rule was
added and produced no model output; version 1.1 is the one that was run.
