# Functional audit on HumanEvalFix

English summary of the protocols `rebuttal-r3-functional-engineering-v1` and
`rebuttal-r3-functional-formal-v1`.

## Question and order of work

The audit asks whether differences in the generated tokens come with
differences in unit-test outcomes.  The protocol was fixed before the first
forward pass of each phase.  It does not change the quality tolerances of the
paper.

An engineering phase used 20 QuixBugs tasks.  The formal phase uses all 164
Python tasks of HumanEvalFix.  HumanEvalFix is taken from
`bigcode-project/octopack` at commit
`e17a8f6470264286bc6a52eb8263582083bf3bf6`, QuixBugs from `jkoppel/QuixBugs` at
commit `4257f44b0ff1181dedaedee6a447e133219fcebf`; `prepare_data.py` checks the
file hashes.  Before any reference test or model result, nine QuixBugs
tasks that obviously overlap HumanEval tasks in meaning were excluded.  The
engineering tasks do not enter the formal statistics.

## Model and prompt

Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`, BF16,
eager attention, batch size one, Transformers 5.14.1, TF32 off, seed 20261101.
The manifest records the SHA-256 of every weight shard, of the tokenizer and of
the code.

The prompt uses the model's chat template and contains the repair instruction,
the description and the buggy source.  The model is asked for one Python code
block and continues a prefix that is already started.  The reference
implementation and the tests are used only offline, to place the boundary and
to evaluate; they are never given to the generator.

The copied span is the common character prefix of the buggy source and the
reference implementation, moved back to a full token boundary and limited to
its last 512 tokens; source and target share the same token IDs there.  The
target prefix before the span is fully computed.  The span location comes from
an oracle and is the same for every path, so the scores are not standard
HumanEvalFix scores.

## Five paths

1. `pf_one_chunk`: the span recomputed in one pass; the ordinary reference.
2. `pf_split`: the first L-1 tokens recomputed, then the boundary token; the
   reference with the same split as `tx_b1`.
3. `tx_b1`: the first L-1 source states relocated with the RoPE correction,
   then the last token forwarded.
4. `suffix50`: the first L-ceil(L/2) states relocated, then the last ceil(L/2)
   tokens forwarded through all layers.
5. `pf_suffix50`: two recomputation passes with the same split as `suffix50`.

No latency or speed is reported.

## Output and execution

Every path generates greedily, at most 512 new tokens, and stops at the frozen
end-of-sequence tokens or at the first closing code fence on a line of its own.
The candidate function is the copied prefix followed by the generated suffix.
The reference answer is never used to repair, cut or complete an output.
Truncated outputs count as failures.  A fixed 64-token diagnostic is stored
separately; if an output ends before 64 tokens, generation continues to 64
tokens for the diagnostic only.

Generated code is run in a sandbox and never on the host: a disposable CPU
container, inside it a chroot, a non-root user (UID and GID 65534), a
default-deny system-call filter, no network, read-only inputs and runtime, and
limits on CPU, memory and time.  `cpu_pod_sandbox.py` and `cpu_pod_worker.py`
implement this backend.  `sandbox.py`, `sandbox_entry.py` and the `Dockerfile`
are an earlier Docker backend that is kept but was not used for the reported
run.

Two QuixBugs tests (knapsack and levenshtein) skip one slow case each, as their
authors intended.  The expected number of skips is fixed per task; any other
skip is an evaluation error.

## Controls and the gate between phases

Before any forward pass, every reference implementation must pass its tests
and every buggy implementation must fail them, and five hand-written safety
controls (pass, failure, exception, timeout, isolation) must pass in the final
runtime.  The shortest and the longest span are also used as model controls:
repeated `pf_split` is identical, the boundary step from the cache computed
under the target prefix reproduces it, the source cache is not modified, and
cache lengths are correct.

The formal phase required all controls to pass, at least 5 of 20 engineering
tasks solved by `pf_one_chunk`, an evaluable output for every path, and no
leak of future reference tokens.  The gate depends on the implementation and
on PF only, not on how the other paths perform.

## Statistics

The main comparison is the paired difference in pass rate between `tx_b1` and
`pf_one_chunk`; `suffix50` against `pf_one_chunk` is the second comparison.
The analysis uses 10,000 paired bootstrap resamples over tasks and reports the
four cells (both pass, PF passes and the candidate fails, PF fails and the
candidate passes, both fail), split by whether the two outputs are identical.
Intervals for the two comparisons use Bonferroni-adjusted percentiles
(1.25% to 98.75%); pointwise 95% intervals are also given.  Exact McNemar tests
are corrected with Holm's method.  The split-matched references separate
numerical effects of the split from relocation; they do not replace one-pass
PF as the reference for pass rates.  With 164 tasks the audit is not powered to
certify non-inferiority within one point.

## Steps

1. `prepare_data.py` downloads and verifies the pinned sources and writes the
   generation inputs and, separately, the evaluation file with references and
   tests.  It runs no code.
2. `cpu_pod_sandbox.py prepare` and `preflight`, `check_cpu_pod_safety.py` and
   `check_controls.py` build the sandbox runtime and run the safety and
   reference controls inside it.
3. `prepare_manifest.py` freezes the token geometry, the weights, the code and
   the task hashes.  It loads only the tokenizer.
4. `run_functional_phase.sh` runs `gpu_run.py` on the pinned GPU.  It needs
   `KV_CONTROL_PYTHON` and `KV_CONTROL_GPU_UUID`.
5. `evaluate_outputs.py` evaluates the generated functions in the sandbox and
   writes the paired statistics.
