# A11: PIE dual-contract alignment

This directory contains a new, sequentially frozen experiment.  It does not
alter the immutable A1--A10 result families.

Primary sources:

- ICLR 2025 paper: `Let the Code LLM Edit Itself When You Edit the Code`;
- author repository commit `b1cd08eb494c51905c6f34797458adf7f78289c6`;
- author insertion data SHA-256
  `0296d2ef679a913646e41d0563552a725ae2bdfc7e5b798d814c48f767c2efd6`;
- DeepSeek-Coder-1.3B reproduction pin
  `c919139c3a9b4070729c8b2cca4847ab29ca8d94`.

The released repository is a minimal insertion example, not a complete
reproduction package.  A11 therefore uses the precise name **PIE-style
reproduction on the released insertion protocol/data**.  It imports the
authors' pinned model implementation and records all compatibility changes;
it does not claim to reproduce every table in the ICLR paper.

The released-contract stage has three paths:

- `pf`: retain the unchanged pre-edit prefix and recompute the inserted region
  plus the unchanged suffix in one target-prefix chunk;
- `pie_released`: forward only the inserted tokens, rephase cached suffix keys,
  keep cached suffix values, and use the authors' released final-token refresh;
- `pie_b1`: use the same mapped cache but construct the endpoint with a standard
  causal final-token forward.

The first PIE path is used for released-code EM/ES consistency. The second
isolates whether the relocated suffix cache supports an ordinary executable
decoder endpoint; it is a boundary-schedule control, not a second relocation
mechanism.

The initial v1.0 controls found material eager-BF16 drift between semantically
equivalent one-chunk and split PF schedules before any formal case ran.
Amendment 001 therefore keeps one-chunk PF for timing and the released EM/ES
comparison, while continuation quality uses an untimed recipient-gold anchor
with the same endpoint schedule as each candidate. The failed v1.0 controls
remain immutable and v1.1 uses a new manifest and output root.

Only if that stage reproduces the released next-line regime, a third,
pre-frozen path is executed:

- `suffix30`: start from PIE relocation and use an ordinary full-layer forward
  to recompute the final 30% of the unchanged suffix. It is timed in a new
  balanced pair with PF in the same Stage 3 invocation.

The same cases report both the authors' cache-update window and an
endpoint-complete 64-token task window. The public
`PUBLIC_PROTOCOL_SUMMARY.json` and `PUBLIC_EVIDENCE_SUMMARY.json`, together
with the final analyses, bind the estimands, schedule amendment, case-selection
identity, stopping decisions, and canonical receipt digests used in the paper.

## Public reproduction

Validate the reported aggregate and its bound evidence from the repository root:

```bash
python3 scripts/validate_public_artifact.py --root .
```

This release includes the complete paper-bearing A11 code path and
portable entry points:

- `prepare_manifest.py` constructs the frozen case manifest from the pinned
  released insertion data;
- `run.py` executes controls, released-contract paths, endpoint-complete
  continuation, and the frozen suffix30 follow-up;
- `analyze.py` produces the gate decisions and casewise tables; and
- `prepare_manifest_public.py`, `run_public.py`, and
  `analyze_public.py` reconstruct a fresh manifest and invoke those same
  implementation paths without canonical machine-history dependencies;
- `verify_compact_results.py` exports privacy-safe rows from any completed run
  and, without a model forward, recomputes the three-path/four-horizon means,
  max-T bounds, continuous trajectory metrics, and gates; and
- the tests under `tests/pie_dual_contract/` cover both the paper helpers and
  public entry points.

`PUBLIC_PROTOCOL_SUMMARY.json` and `PUBLIC_EVIDENCE_SUMMARY.json` bind the
public scientific procedure to the canonical identities recorded by the
reported evidence. After materializing the pinned DeepSeek-Coder snapshot,
PIE code revision, and 247 MB insertion file described in `REPRODUCE.md`, use
the three `*_public.py` entry points in prepare, run, and analyze order.
For a no-forward check of the reported numbers, run the compact verifier on
`results/a11/pie_dual_contract_v1_1/analysis/public-case-rows.jsonl` as
shown in `REPRODUCE.md`.
