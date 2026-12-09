# Audit A2: Kernel-shape boundary

## Question

Where does executable raw relocation beat target-prefix parallel prefill at
replay scope, and how does the boundary depend on tensor shape?

## Finding

Measured replay speed depends on context length, copied-span length, model, and
kernel shape. Qwen crosses the raw execution break-even at one long-context
cell, while SmolLM2 has a favorable shorter-context cell. Neither result
improves input prefill, establishes an HBM-utilization claim, or supplies a
quality pass by itself.

Claims: `C002`, `C005`, and `C007`--`C010` in
[`results/claims_evidence.csv`](../../results/claims_evidence.csv).

## Paper code

- Runners: `experiments/e1_oracle_benchmark.py` and
  `experiments/e1_second_model_matched_benchmark.py`.
- Analyzers shared with the matched quality audit:
  `experiments/e2_analyze.py`, `experiments/e2_analyze_v2.py`, and
  `scripts/reanalyze_a2_compact.py`.
- Tests: `tests/test_benchmark_helpers.py`,
  `tests/test_e2_full_helpers.py`, and
  `tests/test_second_model_helpers.py`, plus
  `tests/test_remaining_compact_reanalysis.py`.

## Canonical evidence

- timing tables and plot inputs under `results/derived/`;
- raw timing artifacts indexed by `results/raw/INDEX.csv`.

## Compatibility paths

The immutable timing drivers retain the stem `experiments/e1_*`; paired quality
controls referenced by this audit retain `experiments/e2_*`.

## Verify

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
python3 scripts/reanalyze_a2_compact.py --output runs/a2.json
python3 -m pytest -q tests/test_remaining_compact_reanalysis.py
```

The compact command rebuilds and checks all 285 latency rows, 764 phase rows,
14 prefill rows, and 55 process summaries from the retained measured JSON.
Exact CUDA timing regeneration still requires the pinned model,
hardware/backend, shapes, and warm-up schedule in `REPRODUCE.md`; both timing
runners are included.
