# Swapping the passage that follows the span

English summary of the protocol `rebuttal-no-future-b-v1.2`.

## Purpose and scope

In the repeated-text probe (A3) the target prefix is C + A + B + G and the 64
tokens B that are scored already occur in the prefix.  This control tests
whether that occurrence of B decides the quality failure of direct relocation.
It was designed after the earlier results were known.  The manifest, the code
and the statistics were fixed before the formal forward passes of this control.
Nothing is trained, no repair module is added, and no earlier protocol, data or
decision is changed.  It reports quality only.

SmolLM2-1.7B and Qwen2.5-1.5B each keep all 90 primary cases of their original
protocol; each model's original warm-up case is used as an implementation
control.  The two models were sampled from different token streams, so the
cases are not the same across models.  Both models were fixed at preparation
time.

## The single manipulation

The original history is C + A + B + G and the paired history is C + A + D + G,
with C = 128, A = 512, B = D = 64 and G = 1,344 tokens.  Both histories have
2,048 tokens, both copy A at the output, and 64 tokens are then generated.  C,
A, G, the source positions and the target positions are identical.

D is another segment of the same pinned WikiText-2 test token stream.  Its
token indices are disjoint from the C, A, B and G of every primary and warm-up
case of that model, and each case has its own D.  Candidate 64-token blocks
are non-overlapping and are ordered by the SHA-256 of a fixed namespace, the
model name, the case ID and the start index.  D is held out by index; it is not
a new article or a new corpus.

Preparation checks that the complete B does not occur anywhere in the D
history followed by the copied A, including across the joins.  D is chosen from
token structure only; no model result is read.  If the fixed C, A, G and A
already contain B, or no valid D exists, preparation stops.  The manipulation
removes the verbatim occurrence of B.  It does not remove all information
related to B.

## Paths and reference

- `pf_one_chunk`: the 512 copied tokens recomputed under the target prefix.
- `pf_split`: 511 tokens recomputed, then the last token forwarded.
- `tx_b1`: the 511 source states relocated with the same remapping function as
  in the paper, then the last token forwarded.

The quality reference of each arm is its own `pf_split`, which has the same
execution shape as the last step of `tx_b1`.  `pf_one_chunk` is kept and its
difference from `pf_split` is reported.  All paths use BF16, eager attention
and batch size one.

The main comparison follows the greedy tokens of the arm's `pf_split`: both
paths receive the same reference token at every step.  KL, JS, total variation
and top-1 agreement are stored per step.  Independent greedy continuations are
also generated, with EM at 1, 4, 16 and 64 tokens, token agreement and the
first mismatch.  Accuracy and negative log-likelihood on the corpus passage B
are secondary; a drop in both paths is not a recovery of relocation quality.

## Controls

Models and tokenizers are rebuilt from local files of the pinned revisions and
their SHA-256 values are checked.  Preparation only tokenizes.  Transformers
5.14.1 with eager attention is used, TF32 is off, and deterministic algorithms
are required.

Both arms prefill every case again, and the per-layer keys and values of the
source A must be element-wise equal between the arms.  A lies before B or D and
the tensors have the same shape, so this control rules out a change of the
source states.

For each model, on the warm-up case and in both arms: repeating `pf_split`
gives identical results; cropping the first L-1 positions from the cache
computed under the target prefix and forwarding the boundary token reproduces
`pf_split` exactly; the endpoint cache has 2,560 positions and the logits are
finite.  A failed control stops the run and is recorded.

The run uses one GPU and checks it before, after and for every case; one named
background process of at most 2,048 MiB was tolerated.  Case files are created
once and never overwritten.  The analysis refuses an incomplete set of cases.

## Statistics

Main metrics: mean top-1 disagreement (points), mean KL, mean total variation
and EM at 64 tokens.  The main contrast is, per case, the D arm minus the B
arm.  The models are analysed separately.

Source documents are identified by the first-level headings of WikiText.  A
case that spans several articles joins all cases that share an article into
one cluster.  Intervals come from a paired bootstrap over these clusters: seed
20261101, 10,000 resamples, all cases of a drawn cluster kept, case-weighted
means.  The analysis reports the mean of each arm, pointwise 95% intervals and
the interval of the paired difference; within a model, the four main paired
differences also get simultaneous 95% intervals (max-|t|).  No joint coverage
across the two models is claimed.  An interval that includes zero does not
show that the arms are equivalent.

## Versions

Version 1.1 stopped while saving the warm-up result of SmolLM2 because the
warm-up record has no `content_seed` field.  No formal case had run for either
model.  Version 1.2 allows a missing seed for warm-up cases only and adds a
regression test.  Models, the 180 formal cases, the two warm-up cases, the
choice of D, the paths, the metrics and the statistics are unchanged.
