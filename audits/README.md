# Public audit index

The paper and this repository use twelve consecutive audit identifiers. This directory
is the public navigation layer over an immutable experiment repository.

| ID | Semantic name | Main claim IDs | Outcome |
|---|---|---|---|
| [A1](A1_correctness_changed_prefix/README.md) | Correctness and changed-prefix divergence | C001, C003, C004, C006 | Same-prefix checks pass; changed-prefix state is not repaired by position mapping. |
| [A2](A2_kernel_shape/README.md) | Kernel-shape boundary | C002, C005, C007--C010 | Replay speedups are shape-specific and exclude input prefill. |
| [A3](A3_task_viability/README.md) | Task-level viability | C011--C014, C017--C018 | Four frozen cells reject raw relocation under the quality contract. |
| [A4](A4_marginal_anatomy/README.md) | Marginal failure anatomy | C015, C016, C021 | Tail and V-over-K effects recur; their strength varies by model and horizon. |
| [A5](A5_factorial_composition/README.md) | Factorial composition | C019 | The selected marginals do not predict the tiny joint intervention. |
| [A6](A6_fixed_query_interaction/README.md) | Fixed-query K/V interaction | C020 | V has the larger local effect, with material K error and interaction. |
| [A7](A7_reachable_suffix/README.md) | Reachable suffix recomputation | C022 | No non-full-prefill path in the frozen grid passes both gates. |
| [A8](A8_shifted_depth/README.md) | Shifted depth locus | C023 | A later Qwen block has high oracle recovery in both checkpoints. |
| [A9](A9_continuation_horizon/README.md) | Continuation-horizon boundary | C024, C025 | No horizon jointly passes; long-horizon analytical headroom is small. |
| [A10](A10_matched_sdpa/README.md) | Matched HF-SDPA robustness | C026 | PF is faster at replay and H=64 task scope in the named backend cell; TX-B1 still fails quality. |
| [A11](A11_pie_dual_contract/README.md) | PIE dual-contract alignment | C027--C029 | PIE's released line/update contract passes, but endpoint-complete and suffix30 candidates fail continuation quality. |
| [A12](A12_pie_repair_frontier/README.md) | Held-out PIE repair frontier | C030 | Contiguous 10%--70% suffix paths retain speed but fail quality; at 90%, PF is faster and sequence quality still fails. |

Each page separates the scientific claim from its compatibility paths. The
paths are kept byte-stable because frozen protocols and receipts bind them;
the audit labels do not rename or duplicate any result.

All outward-facing claims are cross-indexed in
[`results/claims_evidence.csv`](../results/claims_evidence.csv). Run the
validator from the repository root to verify the navigation pages,
claim sources, manifests, and retained raw evidence:

```bash
python3 scripts/validate_public_artifact.py --root "$PWD"
```
