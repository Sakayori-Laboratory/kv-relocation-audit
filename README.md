# Position Is Not Context: A Resume Contract and Failure Anatomy for KV Relocation

Code, protocols, case lists and aggregate results for the AAAI-27 paper

> Zhiheng Zhang, Zhaofeng Wei, Mujie Xu, Zhixin Zhang, Kunjun Wu.
> *Position Is Not Context: A Resume Contract and Failure Anatomy for KV Relocation.*
> AAAI 2027.

The paper with its supplement is in [`paper.pdf`](paper.pdf).

## What the paper studies

A language model often writes out a span that is already in its context, for
example the unchanged part of a file it is editing.  *KV relocation* skips the
forward pass for such a span: it copies the span's cached keys and values to
the new position and adjusts their rotary phases.  The paper compares this
with what it would replace, one parallel forward pass over the known span
under the new prefix (*parallel forward*, PF).  The comparison uses an
*endpoint-complete resume contract*: the candidate must also produce the
next-token logits, and it is judged on the 64 tokens generated after the span
and on the time for the whole task.  The paper also examines PIE, a published
method that re-rotates caches after code edits, and locates the error of
relocated states with oracle replacements.  No model is trained.

This repository holds what is needed to check and to rerun those experiments.

## Experiments

The paper's experiments are numbered A1 to A12.  Each has a page under
`audits/` that gives its question, finding, code, protocol, evidence files and
verification commands.

| Experiment | What it covers | Question in the paper | Supplement |
|---|---|---|---|
| [A1](audits/A1_correctness_changed_prefix/README.md) | Correctness controls; divergence when the prefix changes | Design and controls; RQ1 | S2 |
| [A2](audits/A2_kernel_shape/README.md) | Timing of the span alone | Design and controls; RQ2 | S2 |
| [A3](audits/A3_task_viability/README.md) | Repeated-text probe on three models; code edits | Design and controls; RQ1 | S2, S3 |
| [A4](audits/A4_marginal_anatomy/README.md) | Oracle replacements by position, depth, and keys or values | RQ4 | S10, S13 |
| [A5](audits/A5_factorial_composition/README.md) | Full grid of oracle replacements | RQ4 | S10, S11 |
| [A6](audits/A6_fixed_query_interaction/README.md) | Fixed-query probe of keys and values | RQ4 | S12 |
| [A7](audits/A7_reachable_suffix/README.md) | Forwarding the suffix | RQ4 | S14 |
| [A8](audits/A8_shifted_depth/README.md) | Depth sweep on the two Qwen models | RQ4 | S15 |
| [A9](audits/A9_continuation_horizon/README.md) | Continuation length and speed limits | RQ2 | S5 |
| [A10](audits/A10_matched_sdpa/README.md) | Scaled-dot-product attention | RQ2 | S6 |
| [A11](audits/A11_pie_dual_contract/README.md) | PIE under its own test and under the continuation test | RQ3 | S3, S7 |
| [A12](audits/A12_pie_repair_frontier/README.md) | Held-out sweep of suffix recomputation on PIE | RQ3 | S8 |

RQ1 is continuation quality, RQ2 is speed, RQ3 is the local test against the
continuation test, and RQ4 is where the error lies.  This is Table S1 of the
supplement, arranged by experiment.

Three further controls were designed after A1--A12 and fixed before they were
run.  They have no A-number.  Their code, protocol summaries and aggregate
results are described in
[`experiments/rebuttal_20261101/README.md`](experiments/rebuttal_20261101/README.md).

| Control | Supplement | Code | Results |
|---|---|---|---|
| Swapping the passage that follows the span | S4 | `experiments/rebuttal_20261101/no_future_b/` | `results/rebuttal_20261101/no_future_b/` |
| Numerical precision on the PIE cases (FP32) | S9 | `experiments/rebuttal_20261101/precision/` | `results/rebuttal_20261101/precision/` |
| Functional audit on HumanEvalFix | S16 | `experiments/rebuttal_20261101/functional/` | `results/rebuttal_20261101/functional/` |

## Names in the code

The code and the result files use the names the methods had while the work was
done.

| In the paper | In the code and the results |
|---|---|
| Reloc+1 | `tx_b1` (TX-B1) |
| PIE+1 | `pie_b1` (PIE-B1) |
| PF, parallel forward | `pf`; `pf_one_chunk` when run in one pass, `pf_split` when the last token is forwarded separately |
| A1 ... A12 | experiment files keep the earlier prefixes `e0` ... `e11` and three named directories; each audit page lists its files under "Compatibility paths" |

File and directory names are not changed because manifests and receipts bind
them by path and SHA-256.

## Layout

| Path | Content |
|---|---|
| `audits/` | One page per experiment, A1 to A12 |
| `src/direct_kv/` | The package: cache relocation and rotary re-phasing for the models used, cache interventions, metrics, verified replay, protocol checks |
| `experiments/` | Runners, analyzers and protocol files |
| `scripts/` | Data preparation, reanalysis and the validator |
| `configs/` | Pinned models, data assets and experiment settings |
| `results/` | Aggregate results, case lists, manifests, and the claim ledger `results/claims_evidence.csv` |
| `figures/` | Renderers and input tables of the three empirical figures |
| `theory/` | A note and an executable counterexample on position-only KV reuse (A1) |
| `tests/` | Unit and integration tests |
| `requirements/` | Pinned Python requirements |

## Install and check

Python 3.12 is the version the experiments ran on.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements/analysis.txt
.venv/bin/python -m pip install -e . --no-deps
```

Check the released evidence chains (standard library only):

```bash
python3 scripts/validate_public_artifact.py --root .
```

It ends with `"status": "pass"`.  It checks the 30 rows of the claim ledger
against their source files, the hash chains of the retained records, and the
aggregate decisions of A10 to A12.

Run the tests that need no model weights:

```bash
.venv/bin/python -m pip install -r requirements/torch-cpu.txt
.venv/bin/python -m pip install -r requirements/experiment.txt
.venv/bin/python -m pip install -r requirements/data.txt
.venv/bin/python -m pytest -q
```

Some tests are skipped because they need per-case records that are not part of
this release; the skip messages say which.

[`REPRODUCE.md`](REPRODUCE.md) gives the reanalysis commands, the model and
data assets, and the command sequences for new GPU runs.

## Models and data

Nothing below is redistributed here.  Revisions and hashes are in `configs/`
and in `REPRODUCE.md`.

| Asset | Identifier | Revision |
|---|---|---|
| SmolLM2-1.7B | `HuggingFaceTB/SmolLM2-1.7B` | `effd688a12921b4cc83e3312b6feb579f70f9c71` |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | `8faed761d45a263340a0528343f099c05c9a4323` |
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| DeepSeek-Coder-1.3B | `deepseek-ai/deepseek-coder-1.3b-base` | `c919139c3a9b4070729c8b2cca4847ab29ca8d94` |
| WikiText-2 (test split) | `Salesforce/wikitext`, `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| PIE code and its insertion file `cross_file_first_random5.gz` | <https://github.com/zhenyuhe00/PIE> | `b1cd08eb494c51905c6f34797458adf7f78289c6` |
| Code-edit cases | Flask, Requests and HTTPX repositories | pinned in `experiments/public/A3_CODE_DIFF_PROTOCOL_SUMMARY.md` |
| HumanEvalFix, QuixBugs | pinned in `experiments/rebuttal_20261101/functional/prepare_data.py` | |

## Hardware and software

The experiments ran on a 24-core Intel Xeon 6521P host with NVIDIA RTX PRO 6000
Blackwell GPUs (96 GB), Linux 6.8, Python 3.12.3, PyTorch 2.12.1 with CUDA
13.0, and Transformers 5.14.1.  The PIE experiments (A11, A12 and the precision
control) run the PIE authors' released code and use Transformers 4.39.1.  All
runs use batch size one; BF16 unless stated.  Timings depend on the hardware
and the software stack and will differ on another machine.

## What is in `results/`, and what is not

Included:

- every aggregate analysis behind the paper's numbers, and the claim ledger
  that maps each number to its files;
- case lists and manifests: case IDs, offsets, lengths and SHA-256 values;
- numeric per-case records where later experiments or the reanalysis scripts
  read them (metrics, timings, hashes);
- for A1 and A2, records that contain token IDs.  Their inputs are synthetic
  sentences defined in this repository (`src/direct_kv/cases.py` and the A1
  runners), not dataset text.

Not included:

- text or token IDs of WikiText-2, of the code repositories, of PIE's data or
  of HumanEvalFix, and generated continuations or programs for them;
- PIE's released file of 18,000 cases and the PIE code;
- model weights;
- the per-case records of A4, A6 and A8, which are large (their manifests and
  aggregate analyses are included), and receipts that identify the machines
  the experiments ran on;
- the original protocol files, except those of A7
  (`experiments/E8_PROTOCOL.md`) and of the formal A10 run
  (`experiments/optimized_backend_robustness/FORMAL_PROTOCOL.md`), which are
  included as they were.  The other protocol files under `experiments/` are
  shorter public versions that leave out machine details and run
  administration.  Where a protocol and its amendments share
  one public version, each of their file names holds a copy of it, and a
  `.sha256` file next to a protocol keeps the digest of the original.  For A11
  and A12, whose originals name the machines they ran on, only the digest is
  kept, and the design is described in `experiments/pie_dual_contract/` and
  `experiments/pie_repair_frontier/`.
  `experiments/public/PROTOCOL_BINDINGS.json` records, for each protocol, the
  SHA-256 of the original file that the evidence was bound to and the SHA-256
  of the file released here.  `SOURCE_CROSSWALK.csv` does the same for code
  files that differ from the version the evidence was bound to.

## Scope

The experiments cover uncorrected, position-adjusted relocation (Reloc+1), PF,
oracle replacements used as diagnostics, suffix forwarding, and the PIE paths.
They do not cover learned corrections, non-contiguous recomputation, batched
serving or compiled graphs.  The limits stated in the paper apply to the
results here.

## Licence

The code and the result files of this repository are released under the MIT
licence; see [`LICENSE`](LICENSE).  Models, datasets and third-party code keep
their own licences.

## Citation

```bibtex
@inproceedings{zhang2027position,
  title     = {Position Is Not Context: A Resume Contract and Failure Anatomy for {KV} Relocation},
  author    = {Zhang, Zhiheng and Wei, Zhaofeng and Xu, Mujie and Zhang, Zhixin and Wu, Kunjun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
