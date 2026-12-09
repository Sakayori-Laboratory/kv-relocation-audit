# E11 finalization and analysis amendment v1.4.1

**Scope:** CUDA-event partition rounding in post-run validation

**Model execution changes:** none

**Outcome inspection before this amendment:** none

E11 v1.4 shard 0 wrote all 45 case artifacts and then stopped during
post-run finalization.  The only observed information was the validator
identity: the independently queried H=256 start-to-end CUDA event duration did
not compare equal, at an absolute tolerance of `1e-9` milliseconds, to the sum
of the independently queried phase durations.  No case payload, timing value,
quality value, aggregate, or model output was opened or inspected before this
amendment was frozen.  Shard 1 was allowed to continue with the unchanged v1.4
runner.

CUDA's `cudaEventElapsedTime` API returns milliseconds through a `float *` and
documents timing resolution of approximately 0.5 microseconds.  The v1.4
runner queries each adjacent phase interval separately and then queries the
full start-to-end interval separately.  Exact decimal equality between the sum
of those independently rounded results and the separately rounded total is
therefore not a valid invariant.

Version 1.4.1 changes only that post-run identity check.  For `m` declared
phases, it predeclares the conservative absolute tolerance

`(m + 1) * 0.0005 milliseconds`,

one documented CUDA-event timing quantum for each of the `m` phase queries and
one for the total query.  The tolerance depends only on the frozen path's
declared number of event intervals, never on an observed outcome.  It is 0.004
ms for PF, 0.0055 ms for TX-B1, and 0.0035 ms for Ideal-B1.

The reportable v1.4 runner, prepared manifest, run fingerprint, cases, case
hashes, timing values, quality values, metrics, bootstrap rules, gates,
thresholds, and interpretation code remain unchanged.  A CPU-only wrapper
hash-pins the frozen v1.4 runner and analyzer, delegates every other case and
timing invariant to the frozen validators, explicitly retains the original
host-minus-CUDA check against the unmodified total, writes the ordinary v1.4
completion ledger, and invokes the frozen analyzer into a fresh `v1_4_1`
derived-output namespace.  Its receipt binds the frozen sources, this
amendment, the wrapper, the raw manifest, and the resulting completion ledger.

Reference: NVIDIA CUDA Runtime API, `cudaEventElapsedTime`, CUDA 13.0:
<https://docs.nvidia.com/cuda/archive/13.0.3/cuda-runtime-api/group__CUDART__EVENT.html>.
