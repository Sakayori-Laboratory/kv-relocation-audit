# Reproduction guide

Run all commands from the repository root.  No model is trained or modified.
There are three levels:

1. **Integrity check.**  Verify the claim ledger, the protocol bindings and the
   retained records.  Needs only the Python standard library.
2. **CPU tests and reanalysis.**  Run the unit tests and recompute the
   statistics from the retained results.
3. **New GPU runs.**  Run an experiment again with its preprocessing, runner
   and analyzer after obtaining the pinned models and data.

Timings measured with CUDA depend on the hardware and the software stack.  A
new run writes its own receipts; it does not reproduce the machine records of
the original runs.

## 1. Integrity check

```bash
python3 scripts/validate_public_artifact.py --root .
```

The command checks:

- the A1--A12 pages and the 30-row ledger that maps each claim to its evidence
  files (`results/claims_evidence.csv`);
- the chains of case, shard, manifest and completion records that are retained;
- the aggregate decisions, including those of A10--A12.

It ends with:

```text
"status": "pass"
```

## 2. CPU tests and reanalysis

Python 3.12 is the version the experiments ran on.  Python 3.13 also works for
the checks in this section.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements/analysis.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pytest -q \
  tests/test_metrics.py \
  tests/test_public_protocols.py \
  tests/test_compact_reanalysis.py \
  tests/test_remaining_compact_reanalysis.py
```

### Reanalysis from compact records (A1--A4, A6, A8)

These scripts recompute the controls, tables, bootstrap statistics and
decisions of the paper from retained numeric records.  They load no model.

```bash
mkdir -p checks
.venv/bin/python scripts/reanalyze_a1_compact.py --output checks/a1_compact.json
.venv/bin/python scripts/reanalyze_a2_compact.py --output checks/a2_compact.json
.venv/bin/python scripts/reanalyze_a3_compact.py --output checks/a3_compact.json
.venv/bin/python scripts/reanalyze_a4_compact.py --output checks/a4_compact.json
.venv/bin/python scripts/reanalyze_a6_compact.py --output checks/a6_compact.json
.venv/bin/python scripts/reanalyze_a8_compact.py --output checks/a8_compact.json
```

Each command writes its result to the output file.  The file has
`"status": "pass"` only if the recomputed statistics and decisions equal the
released aggregate JSON; otherwise the command exits with a nonzero status.  The shared implementation is `src/direct_kv/compact_reanalysis.py`.

### Reanalysis from full case records (A5, A7, A9)

A5, A7 and A9 keep their complete per-case records.  A7 and A9 use their
original analyzers.  A5 uses a wrapper, because the original entry point also
reopens the A4 case records and GPU preflight records, which are not part of
this release.  The wrapper binds the retained manifest and completion record
to the released A5 analysis, rebuilds the comparison with the A4 anchors from
values stored in each case record, and leaves out only the GPU preflight
check.  Parsing, statistics and output writers are the original A5 code.

The A7 and A9 analyzers import their runners, so they need PyTorch and
Transformers (CPU builds are enough).  Output directories must lie inside the
repository.

```bash
.venv/bin/python -m pip install -r requirements/torch-cpu.txt
.venv/bin/python -m pip install -r requirements/experiment.txt
mkdir -p checks/a5_primary checks/a7 checks/a9

.venv/bin/python scripts/reanalyze_a5_public.py \
  --raw-root results/raw/remote/e6/factorial_anatomy_v1 \
  --reference-root results/e6/factorial_anatomy_v1 \
  --output-root checks/a5_primary \
  --config configs/models/smollm2-1.7b-base.yaml \
  --dataset-log results/environment/remote/e4_wikitext_dataset_manifest.json

.venv/bin/python scripts/analyze_e6_factorial_secondary.py \
  --raw-root results/raw/remote/e6/factorial_anatomy_v1 \
  --aggregate-root checks/a5_primary \
  --output checks/a5_secondary.json

.venv/bin/python experiments/e8_analyze.py \
  --raw-root results/raw/remote/e8/reachable_tail_v1 \
  --output-root checks/a7 \
  --config configs/models/smollm2-1.7b-base.yaml \
  --dataset-log results/environment/remote/e4_wikitext_dataset_manifest.json

.venv/bin/python experiments/e11_finalize_analyze_v1_4_1.py \
  --raw-root results/raw/remote/e11/continuation_horizon_v1_4 \
  --output-root checks/a9 \
  --config configs/models/smollm2-1.7b-base.yaml \
  --dataset-log results/environment/remote/e4_wikitext_dataset_manifest.json
```

The A5 wrapper requires every generated JSON and CSV file to be byte-identical
to the released A5 output before it prints `"status": "pass"`.

### A10, A11 and A12 from compact rows

```bash
python3 experiments/optimized_backend_robustness/reanalyze_public_cases.py \
  --case-rows results/optimized_backend_robustness/sdpa_formal_v1/public_case_rows.jsonl \
  --reference-analysis results/optimized_backend_robustness/sdpa_formal_v1/analysis/analysis.json \
  --output checks/a10_compact_reanalysis.json

python3 experiments/pie_dual_contract/verify_compact_results.py verify \
  --rows results/a11/pie_dual_contract_v1_1/analysis/public-case-rows.jsonl \
  --analysis results/a11/pie_dual_contract_v1_1/analysis/analysis-final.json

python3 experiments/pie_repair_frontier/verify_compact_results.py \
  --case-rows results/a12/pie_repair_frontier_v1/analysis/case-rows.csv \
  --frontier-rows results/a12/pie_repair_frontier_v1/analysis/frontier-rows.csv \
  --analysis results/a12/pie_repair_frontier_v1/analysis/analysis-final.json
```

The A10 command must report `matches_retained_analysis: true`.  The A11 command
recomputes PIE's own test and the three continuation paths at 1, 4, 16 and 64
tokens, with their simultaneous bounds and gates.  The A12 command recomputes
the 64-token point estimates and re-evaluates the gates.  None of them loads a
model.

### Figures

```bash
MPLBACKEND=Agg .venv/bin/python figures/build_fig1b_layer_error.py
MPLBACKEND=Agg .venv/bin/python figures/build_fig2_gates.py
MPLBACKEND=Agg .venv/bin/python figures/build_fig3_anatomy.py
```

The scripts check their input tables and write SVG, PDF and PNG files next to
them.  They draw the three empirical figures from frozen tables; they do not
run a model or redo the statistics.

### Full test suite

```bash
.venv/bin/python -m pip install -r requirements/torch-cpu.txt
.venv/bin/python -m pip install -r requirements/experiment.txt
.venv/bin/python -m pip install -r requirements/data.txt
.venv/bin/python -m pip install -e . --no-deps
.venv/bin/python -m pytest -q
```

The tests download no model weights.  Tests that need records outside this
release are skipped with a message.

## 3. Models

No weights are included.  Download the snapshots below, or use the provided
script:

```bash
.venv/bin/python -m pip install -r requirements/experiment.txt
.venv/bin/python scripts/materialize_models.py --source official
```

| Model | Identifier | Revision |
|---|---|---|
| SmolLM2-1.7B | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| DeepSeek-Coder-1.3B | `deepseek-ai/deepseek-coder-1.3b-base` | `c919139c3a9b4070729c8b2cca4847ab29ca8d94` |

The DeepSeek weight file used by A11 and A12 has SHA-256
`a400155e495b4d6b1cd5b05f04c56032b7dbc6bdff940e046a89ffc1cc2fbdcd`.  Hashes of
the remaining model files are in `configs/model_assets.json` and in the
manifests under `results/`.

## 4. Data

### WikiText-2

The repeated-text experiments use the dataset `Salesforce/wikitext`
(`wikitext-2-raw-v1`) at revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
The SHA-256 of the test parquet file is
`5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`.  The sample
manifests hold offsets and hashes, no text and no token arrays.
`scripts/prepare_e4_wikitext.py` and
`scripts/prepare_qwen_replication_wikitext.py` rebuild them.

### Code edits

The 30 code-edit cases come from pinned revisions of Flask, Requests and HTTPX.
`experiments/public/A3_CODE_DIFF_PROTOCOL_SUMMARY.md` records the revisions,
licences and selection rules.  `scripts/prepare_e4e_code_diff.py` rebuilds the
cases from the upstream repositories; their text is not included here.

### PIE

A11, A12 and the precision control use the insertion file
`cross_file_first_random5.gz` released by the PIE authors
(<https://github.com/zhenyuhe00/PIE>, revision
`b1cd08eb494c51905c6f34797458adf7f78289c6`).  It is not redistributed here.  A
local copy must have 247,648,148 bytes and SHA-256
`0296d2ef679a913646e41d0563552a725ae2bdfc7e5b798d814c48f767c2efd6`.

### HumanEvalFix and QuixBugs

`experiments/rebuttal_20261101/functional/prepare_data.py` downloads both from
pinned commits and checks their hashes.

## 5. New GPU runs

The original environment:

- 24-core Intel Xeon 6521P, Linux 6.8.0-101;
- NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 96 GB;
- Python 3.12.3, PyTorch 2.12.1+cu130;
- Transformers 5.14.1 for A1--A10, Transformers 4.39.1 for the PIE code in
  A11--A12;
- BF16, batch size one.

```bash
python3 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install --upgrade pip==26.1.2
.venv-gpu/bin/python -m pip install -r requirements/torch-cu130.txt
.venv-gpu/bin/python -m pip install -r requirements/experiment.txt
.venv-gpu/bin/python -m pip install -r requirements/data.txt
.venv-gpu/bin/python -m pip install -e . --no-deps
.venv-gpu/bin/python -m pip check
```

Each audit page under `audits/` lists the preprocessing script, runner,
analyzer and tests of its experiment under "Paper code".  Run a script with
`--help` first; output paths and the locations of local assets are arguments.
Make sure the GPU is idle before a timing run.

The runners read the protocol files under `experiments/`.  Where the evidence
of the paper was bound to an original protocol file that is not released,
`experiments/public/PROTOCOL_BINDINGS.json` records the SHA-256 of that
original and of the released file, and `src/direct_kv/public_protocols.py`
checks the released bytes before it returns the original identity.  This lets
the retained records verify; it does not claim that the two files are
byte-identical.

### A1 to A9

Most runners of A1--A9 refuse to start unless they are launched through
`scripts/run_with_gpu_guard.sh`.  The guard takes the physical GPU index from
`DNR_GPU_INDEX` (default 1), requires that GPU to be idle (no compute process,
at most 256 MiB in use, at most 5% utilization), writes a preflight record to
`results/environment/remote/preflight/`, and exposes the GPU to the command as
`cuda:0`.  The runners read the released sample lists under `results/`, which
they check by hash.

For example, the repeated-text probe of A3 on SmolLM2-1.7B:

```bash
export DNR_GPU_INDEX=0

.venv-gpu/bin/python scripts/prepare_e4_wikitext.py \
  --sample-manifest runs/a3/sample_manifest.json \
  --dataset-log runs/a3/dataset_log.json
for shard in 0 1; do
  scripts/run_with_gpu_guard.sh .venv-gpu/bin/python experiments/e4_wikitext_replay.py \
    --output-root runs/a3/raw \
    --shard-index "$shard" --num-shards 2 --physical-gpu-index 0
done
.venv-gpu/bin/python experiments/e4_analyze.py \
  --raw-root runs/a3/raw --output-root runs/a3/analysis
```

The first command downloads the pinned WikiText-2 file to
`artifacts/datasets/wikitext/` and rebuilds the sample list; apart from the
recorded Python version it equals `results/e4/wikitext2_replay_sample_manifest.json`.

### A10

A10 has an eligibility stage and a separately frozen formal stage:

```bash
export CUDA_VISIBLE_DEVICES=0
export KV_RELOCATION_PHYSICAL_GPU=0

python3 experiments/optimized_backend_robustness/profile_sdpa_eligibility.py \
  --output runs/a10/eligibility_receipt.json
python3 experiments/optimized_backend_robustness/prepare_public_freeze.py \
  --eligibility-receipt runs/a10/eligibility_receipt.json \
  --output runs/a10/formal_freeze.json
```

Set `KV_RELOCATION_ELIGIBILITY_SHA256` to the SHA-256 of the new eligibility
receipt, then run and analyze the formal stage:

```bash
export KV_RELOCATION_ELIGIBILITY_SHA256=<sha256 of runs/a10/eligibility_receipt.json>
python3 experiments/optimized_backend_robustness/run_sdpa_robustness.py \
  --output-root runs/a10/formal
python3 experiments/optimized_backend_robustness/analyze_sdpa_robustness.py \
  --raw-root runs/a10/formal \
  --output-root runs/a10/analysis
```

### A11 and A12

These experiments run the PIE authors' code, which needs an older Transformers
version, so they use their own environment:

```bash
python3 -m venv .venv-pie
.venv-pie/bin/python -m pip install --upgrade pip==26.1.2
.venv-pie/bin/python -m pip install -r requirements/torch-cu130.txt
.venv-pie/bin/python -m pip install -r experiments/pie_dual_contract/requirements.txt
.venv-pie/bin/python -m pip install -e . --no-deps
```

Let `PIE_DATA`, `PIE_CODE` and `MODEL_DIR` be the insertion file, the PIE
checkout at the pinned revision, and the DeepSeek-Coder snapshot.  The
manifest builders verify all three before they select cases.  `GPU_NAME` is the
name the GPU reports.  Run the commands below with `.venv-pie/bin/python`.

```bash
export CUDA_VISIBLE_DEVICES=0

python3 experiments/pie_dual_contract/prepare_manifest_public.py \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" \
  --manifest runs/a11/manifest.json \
  --physical-gpu 0 --gpu-name "$GPU_NAME"
python3 experiments/pie_dual_contract/run_public.py \
  --stage controls --manifest runs/a11/manifest.json \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" --output-root runs/a11/raw
python3 experiments/pie_dual_contract/run_public.py \
  --stage stage2 --manifest runs/a11/manifest.json \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" --output-root runs/a11/raw
python3 experiments/pie_dual_contract/analyze_public.py \
  --stage stage2 --manifest runs/a11/manifest.json \
  --raw-root runs/a11/raw --output-dir runs/a11/analysis
python3 experiments/pie_dual_contract/run_public.py \
  --stage suffix30 --manifest runs/a11/manifest.json \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" --output-root runs/a11/raw \
  --stage2-gate runs/a11/analysis/stage2-gate.json
python3 experiments/pie_dual_contract/analyze_public.py \
  --stage final --manifest runs/a11/manifest.json \
  --raw-root runs/a11/raw --output-dir runs/a11/analysis
```

After a new A11 run, the compact table can be exported with:

```bash
python3 experiments/pie_dual_contract/verify_compact_results.py export \
  --stage2-cases runs/a11/raw/stage2/cases \
  --suffix30-cases runs/a11/raw/suffix30/cases \
  --output runs/a11/analysis/public-case-rows.jsonl
```

A12 rebuilds and hash-checks the set of cases excluded because A11 used them;
it does not read A11 result files:

```bash
python3 experiments/pie_repair_frontier/prepare_manifest_public.py \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" \
  --manifest runs/a12/manifest.json \
  --physical-gpu 0 --gpu-name "$GPU_NAME"
python3 experiments/pie_repair_frontier/run_public.py \
  --stage controls --manifest runs/a12/manifest.json \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" --output-root runs/a12/raw
python3 experiments/pie_repair_frontier/run_public.py \
  --stage frontier --manifest runs/a12/manifest.json \
  --dataset "$PIE_DATA" --pie-repo "$PIE_CODE" \
  --model-snapshot "$MODEL_DIR" --output-root runs/a12/raw
python3 experiments/pie_repair_frontier/analyze_public.py \
  --manifest runs/a12/manifest.json \
  --raw-root runs/a12/raw --output-dir runs/a12/analysis
```

### The three later controls

See `experiments/rebuttal_20261101/README.md`.

## 6. Reading an experiment

For each experiment, in this order:

1. the audit page and the protocol it names;
2. the files under "Paper code" and their tests;
3. the manifest and the completion record;
4. the analysis JSON and CSV files and the retained case records;
5. the experiment's rows in `results/claims_evidence.csv`.

`results/RESULTS.md` is a readable overview of the results.
