# A3 public protocol summary: code-diff transfer audit

This summary records the final tokenizer-native code-diff protocol and the
relevant evidence for the reported 30-case audit.

## Model, public sources, and selection

- frozen `HuggingFaceTB/SmolLM2-1.7B`, revision
  `effd688a12921b4cc83e3312b6feb579f70f9c71`;
- BF16, batch size one, eager attention, quality-only evaluation;
- pinned public histories of Flask, Requests, and HTTPX, with the exact
  revisions and license evidence recorded in the retained sample manifest;
- deterministic traversal of 500 first-parent, non-merge commits per
  repository;
- exactly 30 cases, ten per repository, selected before model execution by a
  frozen hash score with one case per commit, at most three per path, and
  globally unique copied-span and continuation hashes.

Each case uses an unchanged 512-token suffix immediately before the first
tokenizer-visible edit boundary, a 2048-token recipient prefix, and the next 64
new-file tokens as continuation. The manifest stores hashes and public Git
identities, not source text, decoded prompts, token arrays, commit messages, or
author identities.

## Compared paths and gate

`PF` forwards the complete unchanged suffix under the recipient prefix.
`TX-B1` maps source K/V for its first 511 tokens and forwards the boundary
token once. The audit reports continuation top-1 accuracy and NLL,
PF-relative KL/JS/TV and agreement, immediate agreement, greedy EM64,
new-hunk overlap, repository strata, and leave-one-repository-out point
estimates. No latency or deployment claim is made.

Cases are clustered within repository and evaluated with 10,000 stratified
bootstrap draws. The frozen quality gate requires the loss and disagreement
bounds to remain within one percentage point, immediate agreement of at least
99%, and PF-relative greedy EM64 of at least 29/30.

## Retained evidence

The final sample manifest, prepared run manifest, completion/shard receipts,
30 privacy-safe atomic cases, and aggregate analysis are retained under
`results/e4e/` and `results/raw/remote/e4e/`.
