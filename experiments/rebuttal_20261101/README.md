# Three controls added after the main experiments

The supplement reports three controls that were designed after the main
experiments (A1--A12) and fixed before they were run.  They were added during
the review period, which is why the directory and the protocol identifiers
carry the word `rebuttal` and the date `20261101`; these names are kept because
the frozen manifests record them.  All three report quality only.  None of them
has a timing result.

| Control | Supplement | Code | Released results |
|---|---|---|---|
| Numerical precision on the PIE cases (BF16 and FP32) | S9 | `precision/` | `results/rebuttal_20261101/precision/` |
| Swapping the passage that follows the span (B replaced by D) | S4 | `no_future_b/` | `results/rebuttal_20261101/no_future_b/` |
| Functional audit on HumanEvalFix | S16 | `functional/` | `results/rebuttal_20261101/functional/` |

Each subdirectory has a `PROTOCOL.md` with the design, the controls that must
pass before the formal cases run, and the statistics.

## Names used in the code and the results

| In the paper | In the code and the results |
|---|---|
| Reloc+1 | `tx_b1` |
| PIE+1 | `C` in the precision control (`pie_b1` in A11) |
| PF in one pass | `pf_one_chunk`, or `P` in the precision control |
| PF split before the last token | `pf_split`, or `G` in the precision control |
| Passage B in the prefix / passage D in the prefix | arms `repeated_b` / `no_b` |
| Forwarding the last 50% of the span | `suffix50`; its split-PF counterpart is `pf_suffix50` |

## What is released

- `results/rebuttal_20261101/precision/manifest_v1_1.json`: the 60 formal and 3
  control cases (dataset index, offsets, lengths and SHA-256 values) and the
  hashes of the files the run was bound to.
- `results/rebuttal_20261101/precision/analysis_v1_1.json`: the aggregate
  analysis behind the precision table of the supplement.
- `results/rebuttal_20261101/no_future_b/manifest_v1_2.json`: the 90 cases per
  model, with token-stream intervals, the interval of each replacement passage
  D, source-document clusters and SHA-256 values.
- `results/rebuttal_20261101/no_future_b/analysis_v1_2.json`: the aggregate
  analysis behind the passage-swap table of the supplement.
- `results/rebuttal_20261101/functional/formal_v1_public_summary.json`: pass
  counts for the five paths, the two planned comparisons with one-pass PF, the
  counts of identical outputs, and the list of the 164 tasks with lengths and
  SHA-256 values.

The files in `precision/` and `no_future_b/` are the original records, byte for
byte.  `analysis_v1_1.json` carries three short interpretation notes in
Chinese; their English wording is in `precision/analyze.py`.  The functional
summary is derived from three original records that are
not released; it lists their SHA-256 values.

## What is not released

- Per-case records.  They hold token IDs of WikiText-2 passages, of PIE cases
  and of HumanEvalFix tasks, and the generated programs.
- The functional manifest, which holds task text and token IDs.
- Machine receipts, launcher logs and the records of two earlier attempts that
  stopped before any formal case (see the protocols).
- The original protocol files.  They are written in Chinese and contain
  machine paths and process notes.  The `PROTOCOL.md` files here are English
  summaries of them.  The `source_hashes` in the released manifests refer to
  the original files, so they do not match the files in this directory.

The swap table of the supplement also has descriptive rows (disagreement at
the first position, and how often the greedy output is the passage in the
prefix).  They were counted from the per-case records and are not in the
released aggregate files.

## Running the controls again

A new run needs its own manifest, because a manifest binds the hashes of the
code and protocol files it was prepared with.  The runners are pinned to
physical GPU 1 of the host they ran on.  Before a run, set:

```bash
export CUDA_VISIBLE_DEVICES=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export KV_CONTROL_GPU_UUID=<UUID of physical GPU 1, as printed by nvidia-smi>
```

`gpu_quality_guard.py` stops a run if another process uses that GPU.  One
background process can be tolerated by naming it in
`KV_CONTROL_BACKGROUND_PID` and `KV_CONTROL_BACKGROUND_PROCESS`; it may use at
most 2,048 MiB.

Precision control (the environment of A11, see `REPRODUCE.md`).  It selects
its cases from the A11 manifest, which is not part of this release; create one
with `experiments/pie_dual_contract/prepare_manifest_public.py` and place it at
`results/a11/pie_dual_contract_v1_1/manifest.json` first.

```bash
python experiments/rebuttal_20261101/precision/prepare.py --manifest runs/precision/manifest.json
for stage in controls formal; do
  for dtype in bf16 fp32; do
    python experiments/rebuttal_20261101/precision/run.py --stage "$stage" --dtype "$dtype" \
      --manifest runs/precision/manifest.json --output runs/precision/raw \
      --pie-repo "$PIE_CODE" --dataset "$PIE_DATA" --model-snapshot "$MODEL_DIR"
  done
done
python experiments/rebuttal_20261101/precision/analyze.py --manifest runs/precision/manifest.json \
  --output runs/precision/raw --analysis runs/precision/analysis.json
```

Passage-swap control (the environment of A1--A10):

```bash
python experiments/rebuttal_20261101/no_future_b/prepare.py --smol-model "$SMOL_DIR" \
  --qwen-model "$QWEN_DIR" --dataset "$WIKITEXT_TEST_PARQUET" --output runs/swap/manifest.json
for model in smol qwen; do
  python experiments/rebuttal_20261101/no_future_b/run.py --manifest runs/swap/manifest.json \
    --model "$model" --model-path "$MODEL_PATH" --dataset "$WIKITEXT_TEST_PARQUET" \
    --physical-gpu 1 --output "runs/swap/raw/$model"
done
python experiments/rebuttal_20261101/no_future_b/analyze.py --manifest runs/swap/manifest.json \
  --raw runs/swap/raw --output runs/swap/analysis.json
```

Here `$MODEL_PATH` is `$SMOL_DIR` for `smol` and `$QWEN_DIR` for `qwen`.

Functional audit: see `functional/PROTOCOL.md`.  Generated programs are run
only inside a sandbox; no script here runs them on the host.

## Tests

```bash
python -m pytest -q tests/test_rebuttal_gpu_guard.py tests/test_rebuttal_precision.py \
  tests/test_rebuttal_no_future_b.py
python -m unittest discover -s experiments/rebuttal_20261101/functional -p 'test_*.py'
```

The tests use hand-written fixtures.  They load no model and run no generated
code.  Two precision tests are skipped when the A11 manifest is absent.
