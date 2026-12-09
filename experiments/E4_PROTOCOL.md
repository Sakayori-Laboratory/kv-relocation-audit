# A3 public protocol summary: natural-text task audit

This summary records the scientific contract for the frozen WikiText-2
copied-output audit.

## Model, data, and cases

- frozen `HuggingFaceTB/SmolLM2-1.7B`, revision
  `effd688a12921b4cc83e3312b6feb579f70f9c71`;
- BF16, batch size one, eager attention, no training, selector, correction, or
  fallback;
- WikiText-2 raw test split, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`;
- deterministic token-stream construction with content seeds 11, 23, and 47;
- 90 primary cases (`N=2048`, `L=512`, continuation 64), the same 90 starts
  for the low-copy control (`N=2048`, `L=32`), and the first 10 primary cases
  for the long-context control (`N=7616`, `L=512`).

The target prefix is assembled in token space as natural context, one source
occurrence of the copied span, its natural continuation, and a disjoint
natural-text bridge. The oracle output repeats the exact source span and is
scored on the following 64 natural continuation tokens.

## Compared paths and metrics

`PF` forwards the full copied span once under the recipient prefix. `TX-B1`
rephases and appends source K/V for the first `L-1` positions and forwards the
boundary token once. The audit measures aligned continuation accuracy and NLL,
PF-relative KL/JS/TV and top-1 agreement, greedy 64-token agreement, replay and
task latency, and peak incremental allocation. Input prefill remains separate.

The independent unit is a complete case. The analysis uses 10,000 paired,
content-stratified bootstrap draws. The primary quality gate requires at most
one percentage point of accuracy loss, its confidence bound to remain inside
that margin, immediate top-1 agreement of at least 99%, and PF-relative greedy
EM64 of at least 95%. Speed also requires a positive paired lower bound. All
regimes and outcomes are reported; controls cannot rescue a failed primary
cell.

## Retained evidence

The immutable sample manifest, prepared run manifest, shard receipts, atomic
case files, completion records, and aggregate tables are retained under
`results/e4/` and `results/raw/remote/e4/`.
