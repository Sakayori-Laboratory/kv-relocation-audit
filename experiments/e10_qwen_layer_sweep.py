#!/usr/bin/env python3
"""Run the prospectively frozen E10 Qwen normalized-depth sweep.

E10 reuses the E5b/E5c recipient-state construction and metrics, while writing
to an independent namespace.  ``--prepare-only`` is CPU-only and must complete
before any reportable E10 model forward.  The six oracle blocks form an
exhaustive normalized-depth partition; they are diagnostic interventions, not
reachable repairs or timing measurements.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import e5b_qwen_failure_anatomy as qwen  # noqa: E402
from direct_kv.hf_qwen import clone_dynamic_cache  # noqa: E402
from direct_kv.hf_rope import native_rotary_cos_sin  # noqa: E402


PROTOCOL_VERSION = "e10-qwen-layer-sweep-v1.1"
PROTOCOL_SHA256 = "c15a71a49a70ee6a4980c8894765736eeb19c73b15e79a23e45ca5c6eb86b1be"
CASE_SCHEMA_VERSION = "e10-qwen-layer-sweep-case-v1.1"
RUN_SCHEMA_VERSION = "e10-qwen-layer-sweep-run-v1.1"
SHARD_SCHEMA_VERSION = "e10-qwen-layer-sweep-shard-v1.1"
COMPLETION_SCHEMA_VERSION = "e10-qwen-layer-sweep-completion-v1.1"
NUM_SHARDS = 2
EXPECTED_CASES = 90
GOLD_PATH = qwen.PF_SPLIT_PATH
RAW_PATH = qwen.RAW_PATH
MIDDLE_PATH = "layers_norm_08_11_of_24__qwen_09_13"

OUTPUT_RELATIVE = {
    "qwen2p5_1p5b_base": "results/raw/remote/e10/qwen1p5b_layer_sweep_v1_1",
    "qwen2p5_7b_instruct": "results/raw/remote/e10/qwen7b_layer_sweep_v1_1",
}
PARENT_OUTPUT_RELATIVE = {
    "qwen2p5_1p5b_base": "results/raw/remote/e5b/qwen_replication_v1",
    "qwen2p5_7b_instruct": "results/raw/remote/e4c_e5c/qwen7b_replication_v1",
}

PARENT_FROZEN_FILES = {
    "qwen_protocol": (
        "experiments/E5B_E4C_E5C_PROTOCOL.md",
        "62cce47ac8e1f23d97f3033771bc4de5bc930818a3ab7883964cd584e11eb7f7",
    ),
    "qwen_runner": (
        "experiments/e5b_qwen_failure_anatomy.py",
        "a4d9381590b30e3f70f3a94dc983c4539991d6e0d132d7822e1e2e58ec8d4df8",
    ),
    "qwen_analyzer": (
        "experiments/e5b_qwen_analyze.py",
        "12fa4177958ca252e2658b37f0d7cec0f27c126ec027c87e532529da9fea9add",
    ),
    "qwen1p5b_completion": (
        "results/raw/remote/e5b/qwen_replication_v1/completion.json",
        "c54d2068ac4a9312699e3dbd3f59e9253c96c45089c70b86c14b895ab2bf6a49",
    ),
    "qwen1p5b_analysis": (
        "results/e5b/qwen_replication_v1/analysis.json",
        "e8495df6d8cbf15789310f653b185d06b4f3b289e3c01deb3f942c26da07731f",
    ),
    "qwen7b_completion": (
        "results/raw/remote/e4c_e5c/qwen7b_replication_v1/completion.json",
        "a3e7c707359763ca05b7c8307418e97dbeceb4916ca21be2c0e9b2c5af578e57",
    ),
    "qwen7b_analysis": (
        "results/e4c_e5c/qwen7b_replication_v1/analysis.json",
        "494858581a6e2b6240195117499e97382d0055a32831b673bae7a81f86b844bd",
    ),
}


def normalized_depth_blocks() -> tuple[dict[str, Any], ...]:
    """Map the six frozen Smol depth sixths into all 28 Qwen layers."""

    specs: list[dict[str, Any]] = []
    expected = (
        (0, 1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12, 13),
        (14, 15, 16, 17, 18),
        (19, 20, 21, 22),
        (23, 24, 25, 26, 27),
    )
    for block, wanted in enumerate(expected):
        source_start = 4 * block
        source_end = source_start + 4
        selected = tuple(
            layer
            for layer in range(qwen.EXPECTED_LAYERS)
            if 2 * qwen.EXPECTED_LAYERS * source_start
            <= 24 * (2 * layer + 1)
            < 2 * qwen.EXPECTED_LAYERS * source_end
        )
        if selected != wanted:
            raise AssertionError("normalized Qwen depth partition changed")
        specs.append(
            {
                "path": (
                    f"layers_norm_{source_start:02d}_{source_end - 1:02d}_of_24"
                    f"__qwen_{selected[0]:02d}_{selected[-1]:02d}"
                ),
                "axis": "layer",
                "smol_interval": [source_start, source_end],
                "layer_indices": list(selected),
                "oracle_fraction": len(selected) / qwen.EXPECTED_LAYERS,
            }
        )
    flattened = [layer for spec in specs for layer in spec["layer_indices"]]
    if flattened != list(range(qwen.EXPECTED_LAYERS)):
        raise AssertionError("E10 blocks must cover each Qwen layer exactly once")
    if specs[2]["path"] != MIDDLE_PATH:
        raise AssertionError("E10 middle path no longer matches E5b/E5c")
    return tuple(specs)


BLOCK_SPECS = normalized_depth_blocks()
BLOCK_PATHS = tuple(str(spec["path"]) for spec in BLOCK_SPECS)
PATH_IDS = (GOLD_PATH, RAW_PATH, *BLOCK_PATHS)


def _verified_parent_case_binding(
    parent_case_id: str, *, variant: str
) -> dict[str, str]:
    """Resolve one immutable parent case through its frozen completion ledger."""

    completion_path = PROJECT_ROOT / PARENT_OUTPUT_RELATIVE[variant] / "completion.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if (
        completion.get("status") != "complete"
        or completion.get("variant") != variant
        or completion.get("complete_cases") != EXPECTED_CASES
        or completion.get("correctness_gates", {}).get("all_case_gates_passed")
        is not True
    ):
        raise RuntimeError(f"{variant} parent completion contract differs")
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != EXPECTED_CASES:
        raise RuntimeError(f"{variant} parent completion evidence is incomplete")
    by_id: dict[str, Mapping[str, Any]] = {}
    for item in evidence:
        case_id = str(item.get("case_id"))
        if case_id in by_id:
            raise RuntimeError(f"{variant} parent completion has duplicate case evidence")
        by_id[case_id] = item
    item = by_id.get(parent_case_id)
    if item is None:
        raise RuntimeError(f"{variant} parent completion lacks {parent_case_id}")
    expected_path = (
        PROJECT_ROOT
        / PARENT_OUTPUT_RELATIVE[variant]
        / f"shard_{int(parent_case_id.rsplit('g', 1)[1]) % NUM_SHARDS:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{parent_case_id}.json"
    )
    recorded_path = qwen.resolve_project_path(Path(str(item.get("path"))))
    if recorded_path != expected_path.resolve():
        raise RuntimeError(f"{variant} parent case path differs for {parent_case_id}")
    recorded_sha = str(item.get("sha256"))
    if canonicalized_sha256_file(recorded_path) != recorded_sha:
        raise RuntimeError(f"{variant} parent case hash differs for {parent_case_id}")
    return {
        "path": recorded_path.relative_to(PROJECT_ROOT).as_posix(),
        "sha256": recorded_sha,
    }


def case_plan(
    sample_manifest: Mapping[str, Any], *, variant: str, bind_parent_cases: bool = False
) -> list[dict[str, Any]]:
    """Build the same ordered 90-case cohort without any greedy allocation."""

    parent = qwen.primary_case_plan(sample_manifest, variant=variant)
    plan = []
    for entry in parent:
        item = {
            "case_id": f"e10--{entry['case_id']}",
            "parent_case_id": str(entry["case_id"]),
            "sample_id": str(entry["sample_id"]),
            "global_index": int(entry["global_index"]),
            "content_seed": int(entry["content_seed"]),
            "regime": str(entry["regime"]),
            "token_hashes": dict(entry["token_hashes"]),
        }
        if bind_parent_cases:
            item["parent_case"] = _verified_parent_case_binding(
                str(entry["case_id"]), variant=variant
            )
        plan.append(item)
    if len(plan) != EXPECTED_CASES:
        raise RuntimeError("E10 requires exactly 90 cases")
    if Counter(item["content_seed"] for item in plan) != Counter(
        {11: 30, 23: 30, 47: 30}
    ):
        raise RuntimeError("E10 content strata changed")
    if [item["global_index"] for item in plan] != list(range(EXPECTED_CASES)):
        raise RuntimeError("E10 case order changed")
    return plan


def shard_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int
) -> list[dict[str, Any]]:
    if not 0 <= shard_index < NUM_SHARDS:
        raise ValueError("E10 requires shard index zero or one")
    return [
        dict(entry)
        for entry in plan
        if int(entry["global_index"]) % NUM_SHARDS == shard_index
    ]


def case_path(output_root: Path, entry: Mapping[str, Any], shard_index: int) -> Path:
    return (
        output_root
        / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{entry['case_id']}.json"
    )


def parent_case_path(entry: Mapping[str, Any], variant: str) -> Path:
    binding = entry.get("parent_case")
    if not isinstance(binding, Mapping):
        raise RuntimeError("E10 plan lacks its immutable parent-case binding")
    expected = _verified_parent_case_binding(
        str(entry["parent_case_id"]), variant=variant
    )
    if dict(binding) != expected:
        raise RuntimeError("E10 parent-case binding differs from frozen completion")
    path = qwen.resolve_project_path(Path(str(binding["path"])))
    if canonicalized_sha256_file(path) != binding["sha256"]:
        raise RuntimeError("E10 parent case changed after manifest preparation")
    return path


def verify_parent_files() -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, (relative, expected) in PARENT_FROZEN_FILES.items():
        actual = canonicalized_sha256_file(PROJECT_ROOT / relative)
        if actual != expected:
            raise RuntimeError(
                f"immutable E10 parent mismatch for {name}: {actual} != {expected}"
            )
        observed[name] = actual
    return observed


def provenance_hashes(args: argparse.Namespace) -> dict[str, str]:
    observed = verify_parent_files()
    paths = {
        "protocol": PROJECT_ROOT / "experiments/E10_QWEN_LAYER_SWEEP_PROTOCOL.md",
        "protocol_sidecar": (
            PROJECT_ROOT / "experiments/E10_QWEN_LAYER_SWEEP_PROTOCOL.sha256"
        ),
        "execution_amendment": (
            PROJECT_ROOT / "experiments/E10_EXECUTION_AMENDMENT_V1_1.md"
        ),
        "runner": Path(__file__),
        "analyzer": args.analyzer,
        "sample_manifest": args.sample_manifest,
        "dataset_log": args.dataset_log,
        "tokenizer_identity": args.tokenizer_identity,
        "data_builder": args.builder,
        "checkpoint_builder": args.checkpoint_builder,
        "model_config_yaml": args.config,
        "checkpoint_manifest": args.model_manifest,
        "cache_interventions": PROJECT_ROOT / "src/direct_kv/cache_interventions.py",
        "qwen_cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
    }
    for index, path in enumerate(args.environment_evidence):
        paths[f"environment_{index:02d}_{path.name}"] = path
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing E10 provenance input {name}: {path}")
        observed[name] = canonicalized_sha256_file(path)
    if observed["protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("E10 protocol hash differs from the frozen constant")
    sidecar = paths["protocol_sidecar"].read_text(encoding="utf-8").strip()
    if sidecar != f"{PROTOCOL_SHA256}  E10_QWEN_LAYER_SWEEP_PROTOCOL.md":
        raise RuntimeError("E10 protocol sidecar is malformed")
    return observed


def fingerprint_payload(
    *,
    spec: qwen.ModelSpec,
    sample_manifest: Mapping[str, Any],
    plan: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "variant": spec.variant,
        "model": qwen.model_spec_payload(spec),
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "batch_size": 1,
        "timing_claim_allowed": False,
        "greedy_generation_allowed": False,
        "oracle_interventions_are_not_repairs": True,
        "workload": {
            "regime": qwen.PRIMARY_REGIME,
            "n": qwen.N_TOKENS,
            "l": qwen.L_TOKENS,
            "mapped_tokens": qwen.MAPPED_TOKENS,
            "b": qwen.B_TOKENS,
            "source_start": qwen.SOURCE_START,
            "sample_manifest_canonical_sha256": sample_manifest[
                "canonical_payload_sha256_without_this_field"
            ],
        },
        "num_shards": NUM_SHARDS,
        "paths": [
            {"path": GOLD_PATH, "axis": "control", "oracle_fraction": 1.0},
            {"path": RAW_PATH, "axis": "control", "oracle_fraction": 0.0},
            *[dict(value) for value in BLOCK_SPECS],
        ],
        "plan": [dict(value) for value in plan],
        "provenance_sha256": dict(provenance),
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }


def validate_manifest(
    manifest: Mapping[str, Any], expected_payload: Mapping[str, Any]
) -> None:
    dynamic = {"run_fingerprint", "prepared_at", "status"}
    if set(manifest) != set(expected_payload) | dynamic:
        raise RuntimeError("E10 prepared manifest schema differs")
    if {key: manifest[key] for key in expected_payload} != dict(expected_payload):
        raise RuntimeError("E10 prepared manifest differs from reconstructed contract")
    if manifest["run_fingerprint"] != qwen.canonical_sha256(expected_payload):
        raise RuntimeError("E10 run fingerprint mismatch")
    if manifest["status"] != "prepared_before_any_e10_model_forward":
        raise RuntimeError("E10 prepared status differs")


def ensure_manifest(
    output_root: Path, expected_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    payload = {
        **dict(expected_payload),
        "run_fingerprint": qwen.canonical_sha256(expected_payload),
        "prepared_at": qwen.e4.utc_now(),
        "status": "prepared_before_any_e10_model_forward",
    }
    if not path.exists():
        qwen.e4.atomic_create_json(path, payload)
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(existing, expected_payload)
    return existing, path


def require_manifest(
    output_root: Path, expected_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run E10 --prepare-only before any E10 model execution")
    existing = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(existing, expected_payload)
    return existing, path


def _parent_correctness_gate(
    fresh_paths: Mapping[str, Any], entry: Mapping[str, Any], variant: str
) -> dict[str, bool]:
    parent_path = parent_case_path(entry, variant)
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    comparisons = {
        GOLD_PATH: GOLD_PATH,
        RAW_PATH: RAW_PATH,
        MIDDLE_PATH: MIDDLE_PATH,
    }
    gates: dict[str, bool] = {}
    for fresh_id, parent_id in comparisons.items():
        fresh = fresh_paths[fresh_id]
        old = parent["paths"][parent_id]
        gates[f"{fresh_id}_corpus_correctness_exact"] = (
            fresh["continuation"]["candidate"]["corpus_top1_correct"]
            == old["continuation"]["candidate"]["corpus_top1_correct"]
        )
        gates[f"{fresh_id}_pf_top1_agreement_exact"] = (
            fresh["continuation"]["gold_vs_candidate"]["top1_agreement"]
            == old["continuation"]["gold_vs_candidate"]["top1_agreement"]
        )
        gates[f"{fresh_id}_boundary_top1_exact"] = (
            fresh["boundary_logits_vs_pf_split"]["top1_agreement"]
            == old["boundary_logits_vs_pf_split"]["top1_agreement"]
        )
    if not all(gates.values()):
        failed = [name for name, passed in gates.items() if not passed]
        raise RuntimeError(f"E10 rerun differs from immutable parent: {failed}")
    return gates


def run_one_case(
    model: Any,
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    entry: Mapping[str, Any],
    spec: qwen.ModelSpec,
    *,
    run_fingerprint: str,
    shard_index: int,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    """Execute the eight E10 paths without greedy generation or timing claims."""

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    sample = qwen._find_sample(sample_manifest, str(entry["sample_id"]))
    rebuilt = qwen.e4.reconstruct_regime_tokens(
        token_stream, sample, qwen.PRIMARY_REGIME
    )
    prefix_ids = torch.tensor(
        [rebuilt["target_prefix"]], device="cuda:0", dtype=torch.long
    )
    span_ids = torch.tensor([rebuilt["A"]], device="cuda:0", dtype=torch.long)
    continuation_ids = torch.tensor(
        [rebuilt["B"]], device="cuda:0", dtype=torch.long
    )
    boundary_ids = span_ids[:, -1:]

    prefix_output = model(input_ids=prefix_ids, use_cache=True, **dict(logit_kwargs))
    prefix_cache = prefix_output.past_key_values
    qwen._validate_cache_layout(prefix_cache, spec, qwen.N_TOKENS)
    source_layers = qwen.e1._extract_prefix_layers(prefix_cache)

    pf_body = model(
        input_ids=span_ids[:, :-1],
        past_key_values=clone_dynamic_cache(prefix_cache),
        use_cache=True,
        **dict(logit_kwargs),
    )
    gold_segment = qwen._slice_segment(
        pf_body.past_key_values,
        qwen.N_TOKENS,
        qwen.N_TOKENS + qwen.MAPPED_TOKENS,
    )
    pf_split = model(
        input_ids=boundary_ids,
        past_key_values=clone_dynamic_cache(pf_body.past_key_values),
        use_cache=True,
        **dict(logit_kwargs),
    )
    qwen._validate_cache_layout(
        pf_split.past_key_values, spec, qwen.N_TOKENS + qwen.L_TOKENS
    )

    raw_segment = qwen.e1._map_source_segment(
        model=model,
        source_layers=source_layers,
        source_start=qwen.SOURCE_START,
        target_start=qwen.N_TOKENS,
        length=qwen.MAPPED_TOKENS,
        qwen2_rotary_cos_sin=native_rotary_cos_sin,
        remap_post_rope_keys=qwen.e4.remap_post_rope_keys,
        finish_phase=lambda _name: None,
    )
    raw_cache = qwen._append_segment(prefix_cache, raw_segment)
    tx_raw = model(
        input_ids=boundary_ids,
        past_key_values=raw_cache,
        use_cache=True,
        **dict(logit_kwargs),
    )
    raw_anchor = qwen.e4._replay_output(
        "tx_b1",
        model=model,
        prefix_cache=prefix_cache,
        source_layers=source_layers,
        source_start=qwen.SOURCE_START,
        n_value=qwen.N_TOKENS,
        span_ids=span_ids,
        logit_kwargs=dict(logit_kwargs),
        finish_phase=lambda _name: None,
    )
    raw_anchor_logits_exact = torch.equal(raw_anchor.logits, tx_raw.logits)
    raw_anchor_cache_exact = qwen._cache_exact(
        raw_anchor.past_key_values, tx_raw.past_key_values
    )
    if not raw_anchor_logits_exact or not raw_anchor_cache_exact:
        raise RuntimeError("E10 independent TX-B1 anchor differs from tx_raw")

    raw_snapshot = tuple((key.clone(), value.clone()) for key, value in raw_segment)
    gold_snapshot = tuple((key.clone(), value.clone()) for key, value in gold_segment)
    full_gold, full_budget = qwen._build_hybrid_output(
        model,
        prefix_cache,
        boundary_ids,
        raw_segment,
        gold_segment,
        token_indices=tuple(range(qwen.MAPPED_TOKENS)),
        layer_indices=tuple(range(qwen.EXPECTED_LAYERS)),
        components="both",
        logit_kwargs=logit_kwargs,
    )
    full_gold_exact = torch.equal(full_gold.logits, pf_split.logits) and qwen._cache_exact(
        full_gold.past_key_values, pf_split.past_key_values
    )
    if not full_gold_exact:
        raise RuntimeError("E10 full-gold hybrid differs from PF-split")

    gold_teacher = qwen._teacher_logits(model, pf_split, continuation_ids)
    raw_teacher = qwen._teacher_logits(model, tx_raw, continuation_ids)
    raw_anchor_teacher = qwen._teacher_logits(model, raw_anchor, continuation_ids)
    raw_boolean_exact = (
        raw_teacher.argmax(dim=-1) == continuation_ids
    ).equal(raw_anchor_teacher.argmax(dim=-1) == continuation_ids)
    if not raw_boolean_exact:
        raise RuntimeError("E10 raw anchor Boolean correctness differs")

    empty_budget = qwen.restoration_budget(
        raw_segment,
        token_indices=(),
        layer_indices=tuple(range(qwen.EXPECTED_LAYERS)),
        components="both",
    )
    paths: dict[str, Any] = {}
    paths[GOLD_PATH] = qwen._evaluate_path(
        model,
        pf_split,
        pf_split,
        gold_teacher,
        continuation_ids,
        candidate_teacher_logits=gold_teacher,
        run_all_path_greedy=False,
        pf_split_greedy=None,
        candidate_greedy=None,
        logit_kwargs=logit_kwargs,
        budget=full_budget,
    )
    paths[RAW_PATH] = qwen._evaluate_path(
        model,
        tx_raw,
        pf_split,
        gold_teacher,
        continuation_ids,
        candidate_teacher_logits=raw_teacher,
        run_all_path_greedy=False,
        pf_split_greedy=None,
        candidate_greedy=None,
        logit_kwargs=logit_kwargs,
        budget=empty_budget,
    )
    for block in BLOCK_SPECS:
        layers = tuple(int(value) for value in block["layer_indices"])
        output, budget = qwen._build_hybrid_output(
            model,
            prefix_cache,
            boundary_ids,
            raw_segment,
            gold_segment,
            token_indices=tuple(range(qwen.MAPPED_TOKENS)),
            layer_indices=layers,
            components="both",
            logit_kwargs=logit_kwargs,
        )
        budget["selected_layer_indices_sha256"] = qwen.canonical_sha256(list(layers))
        paths[str(block["path"])] = qwen._evaluate_path(
            model,
            output,
            pf_split,
            gold_teacher,
            continuation_ids,
            candidate_teacher_logits=None,
            run_all_path_greedy=False,
            pf_split_greedy=None,
            candidate_greedy=None,
            logit_kwargs=logit_kwargs,
            budget=budget,
        )
        del output
    if tuple(paths) != PATH_IDS:
        raise AssertionError("E10 path order differs from the frozen grid")

    parent_gates = _parent_correctness_gate(paths, entry, spec.variant)
    segments_unchanged = qwen._segment_unchanged(
        raw_segment, raw_snapshot
    ) and qwen._segment_unchanged(gold_segment, gold_snapshot)
    if not segments_unchanged:
        raise RuntimeError("E10 intervention mutated raw or gold state")
    peak_allocated = int(torch.cuda.max_memory_allocated())
    memory_passed = (
        spec.memory_ceiling_bytes is None
        or peak_allocated <= spec.memory_ceiling_bytes
    )
    if not memory_passed:
        raise RuntimeError("E10 formal case exceeded the 7B memory ceiling")

    payload = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "parent_case_id": entry["parent_case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "variant": spec.variant,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "regime": qwen.PRIMARY_REGIME,
        "n": qwen.N_TOKENS,
        "l": qwen.L_TOKENS,
        "b": qwen.B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "token_hashes": dict(entry["token_hashes"]),
        "oracle_causal_intervention_not_a_deployable_repair": True,
        "timing_claim_allowed": False,
        "greedy_generation_executed": False,
        "paths": paths,
        "correctness_gates": {
            "independent_raw_anchor_boundary_logits_exact": raw_anchor_logits_exact,
            "independent_raw_anchor_cache_exact": raw_anchor_cache_exact,
            "independent_raw_anchor_boolean_correctness_exact": raw_boolean_exact,
            "full_gold_hybrid_equals_pf_split": full_gold_exact,
            "immutable_segments_unchanged": segments_unchanged,
            "parent_rerun": parent_gates,
            "cache_lengths": {
                "prefix": qwen.N_TOKENS,
                "pf_body": qwen.N_TOKENS + qwen.MAPPED_TOKENS,
                "boundary": qwen.N_TOKENS + qwen.L_TOKENS,
                "teacher_final": qwen.N_TOKENS + qwen.L_TOKENS + 63,
            },
        },
        "resource_accounting": {
            "instrumented_wall_seconds_not_a_performance_metric": float(
                time.perf_counter() - started
            ),
            "peak_allocated_bytes_not_a_timing_metric": peak_allocated,
            "memory_ceiling_bytes": spec.memory_ceiling_bytes,
            "memory_ceiling_passed": memory_passed,
        },
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": qwen.e4.utc_now(),
    }
    qwen.e5.assert_public_payload(payload)
    qwen._require_finite_tree(payload, name="e10_case")
    del (
        prefix_output,
        prefix_cache,
        source_layers,
        pf_body,
        pf_split,
        raw_cache,
        tx_raw,
        raw_anchor,
        full_gold,
        gold_teacher,
        raw_teacher,
        raw_anchor_teacher,
        prefix_ids,
        span_ids,
        continuation_ids,
        boundary_ids,
        raw_segment,
        gold_segment,
        raw_snapshot,
        gold_snapshot,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _validate_persisted_path_set(paths: Any) -> None:
    """Validate frozen path membership without relying on JSON object order."""

    if not isinstance(paths, Mapping):
        raise RuntimeError("E10 case paths must be an object")
    observed = tuple(paths)
    if len(observed) != len(PATH_IDS) or set(observed) != set(PATH_IDS):
        raise RuntimeError("E10 case path set mismatch")


def validate_case(payload: Mapping[str, Any], entry: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != CASE_SCHEMA_VERSION:
        raise RuntimeError("E10 case schema mismatch")
    if payload.get("case_id") != entry["case_id"]:
        raise RuntimeError("E10 case identity mismatch")
    if payload.get("run_fingerprint") != manifest["run_fingerprint"]:
        raise RuntimeError("E10 case fingerprint mismatch")
    _validate_persisted_path_set(payload.get("paths"))
    if payload.get("greedy_generation_executed") is not False:
        raise RuntimeError("E10 case unexpectedly ran greedy generation")
    gates = payload.get("correctness_gates", {})
    scalar_gates = [
        gates.get("independent_raw_anchor_boundary_logits_exact"),
        gates.get("independent_raw_anchor_cache_exact"),
        gates.get("independent_raw_anchor_boolean_correctness_exact"),
        gates.get("full_gold_hybrid_equals_pf_split"),
        gates.get("immutable_segments_unchanged"),
        payload.get("resource_accounting", {}).get("memory_ceiling_passed"),
    ]
    parent = gates.get("parent_rerun", {})
    if not all(value is True for value in scalar_gates) or not all(parent.values()):
        raise RuntimeError("E10 case has a failed correctness gate")
    qwen._require_finite_tree(payload, name="e10_case")


def finalize(
    output_root: Path,
    manifest: Mapping[str, Any],
    plan: Sequence[Mapping[str, Any]],
    spec: qwen.ModelSpec,
    *,
    require_complete: bool,
) -> dict[str, Any] | None:
    cases: list[Mapping[str, Any]] = []
    evidence: list[dict[str, str]] = []
    for entry in plan:
        shard_index = int(entry["global_index"]) % NUM_SHARDS
        path = case_path(output_root, entry, shard_index)
        if not path.is_file():
            if require_complete:
                raise RuntimeError(f"missing E10 case {entry['case_id']}")
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_case(payload, entry, manifest)
        cases.append(payload)
        evidence.append(
            {
                "case_id": str(entry["case_id"]),
                "path": qwen._public_path(path, output_root),
                "sha256": canonicalized_sha256_file(path),
            }
        )

    def accuracy(path_id: str) -> float:
        return float(
            sum(
                sum(case["paths"][path_id]["continuation"]["candidate"]["corpus_top1_correct"])
                / qwen.B_TOKENS
                for case in cases
            )
            / EXPECTED_CASES
        )

    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "variant": spec.variant,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": EXPECTED_CASES,
        "paths": list(PATH_IDS),
        "aggregate_accuracy": {path: accuracy(path) for path in PATH_IDS},
        "correctness_gates": {
            "all_case_gates_passed": True,
            "all_layers_covered_once": True,
            "parent_rerun_gates_passed": True,
            "memory_ceiling_all_passed": True,
        },
        "case_evidence": evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": qwen.e4.utc_now(),
    }
    path = output_root / "completion.json"
    if not path.exists():
        qwen.e4.atomic_create_json(path, completion)
    existing = json.loads(path.read_text(encoding="utf-8"))
    left = {key: value for key, value in existing.items() if key != "completed_at"}
    right = {key: value for key, value in completion.items() if key != "completed_at"}
    if left != right:
        raise RuntimeError("existing E10 completion differs from case evidence")
    return existing


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(qwen.MODEL_SPECS), required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-root", type=Path, default=Path("artifacts/models"))
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path(
            "results/e5b/qwen_replication_v1/qwen_wikitext2_replay_sample_manifest.json"
        ),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/qwen_replication_wikitext_dataset_manifest.json"),
    )
    parser.add_argument(
        "--tokenizer-identity",
        type=Path,
        default=Path("results/environment/remote/qwen_replication_tokenizer_identity.json"),
    )
    parser.add_argument(
        "--builder", type=Path, default=Path("scripts/prepare_qwen_replication_wikitext.py")
    )
    parser.add_argument(
        "--checkpoint-builder",
        type=Path,
        default=Path("scripts/build_qwen_checkpoint_manifests.py"),
    )
    parser.add_argument(
        "--analyzer", type=Path, default=Path("experiments/e10_qwen_layer_sweep_analyze.py")
    )
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--environment-evidence", type=Path, action="append")
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=NUM_SHARDS)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def resolve_args(args: argparse.Namespace, spec: qwen.ModelSpec) -> None:
    if args.config is None:
        args.config = Path(spec.config_relative)
    if args.model_manifest is None:
        args.model_manifest = Path(spec.model_manifest_relative)
    if args.output_root is None:
        args.output_root = Path(OUTPUT_RELATIVE[spec.variant])
    if args.environment_evidence is None:
        args.environment_evidence = [
            Path("results/environment/remote/pip_freeze.txt"),
            Path("results/environment/remote/python_torch.txt"),
            Path("requirements/experiment.txt"),
            Path("requirements/torch-cu130.txt"),
        ]
    for name in (
        "config",
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "tokenizer_identity",
        "builder",
        "checkpoint_builder",
        "analyzer",
        "model_manifest",
        "output_root",
    ):
        setattr(args, name, qwen.resolve_project_path(getattr(args, name)))
    args.environment_evidence = [
        qwen.resolve_project_path(path) for path in args.environment_evidence
    ]


def execution_contract(
    args: argparse.Namespace, spec: qwen.ModelSpec
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    sample_manifest = qwen.load_verified_sample_manifest(
        args.sample_manifest, args.dataset_log, args.tokenizer_identity
    )
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise RuntimeError("E10 model YAML is not an object")
    qwen.validate_model_config_yaml(config, spec)
    plan = case_plan(sample_manifest, variant=spec.variant, bind_parent_cases=True)
    provenance = provenance_hashes(args)
    return sample_manifest, plan, fingerprint_payload(
        spec=spec,
        sample_manifest=sample_manifest,
        plan=plan,
        provenance=provenance,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    spec = qwen.MODEL_SPECS[args.variant]
    resolve_args(args, spec)
    if args.prepare_only and args.finalize_only:
        raise ValueError("--prepare-only and --finalize-only are mutually exclusive")
    if args.num_shards != NUM_SHARDS:
        raise ValueError("E10 requires exactly two shards")
    sample_manifest, plan, expected_payload = execution_contract(args, spec)
    if args.prepare_only:
        manifest, path = ensure_manifest(args.output_root, expected_payload)
        print(
            json.dumps(
                {
                    "action": "prepared",
                    "variant": spec.variant,
                    "path": str(path),
                    "planned_cases": len(plan),
                    "run_fingerprint": manifest["run_fingerprint"],
                    "model_forward_executed": False,
                },
                sort_keys=True,
            )
        )
        return

    manifest, manifest_path = require_manifest(args.output_root, expected_payload)
    if args.finalize_only:
        result = finalize(
            args.output_root, manifest, plan, spec, require_complete=True
        )
        print(json.dumps({"action": "finalized", "complete_cases": result["complete_cases"]}))
        return

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("formal E10 execution requires CPython 3.12")
    if transformers.__version__ != qwen.EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError("formal E10 Transformers version mismatch")
    if torch.__version__ != "2.12.1+cu130" or torch.version.cuda != "13.0":
        raise RuntimeError("formal E10 torch/CUDA build mismatch")
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError("E10 GPU execution requires shard and physical GPU indices")
    cublas = qwen.require_deterministic_cuda_environment()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("E10 GPU guard must expose only the declared physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("E10 requires exactly one visible CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu_name = torch.cuda.get_device_name(device)
    if "RTX PRO 6000" not in gpu_name:
        raise RuntimeError(f"unexpected E10 GPU {gpu_name}")
    preflight = qwen.e4.latest_guard_preflight(args.physical_gpu_index)

    model_path = args.model_root / spec.local_slug / spec.revision
    checkpoint = json.loads(args.model_manifest.read_text(encoding="utf-8"))
    role = qwen._checkpoint_role(spec)
    qwen.checkpoint_evidence.validate_checkpoint_manifest(checkpoint, model_path, role)
    token_stream = qwen.rebuild_verified_token_stream(
        model_path=model_path,
        dataset_root=args.dataset_root,
        sample_manifest=sample_manifest,
        role=role,
    )
    seed = 20260730 + int(args.shard_index)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    qwen.validate_loaded_model(model, spec)
    logit_name, logit_kwargs = qwen.e1._last_logit_kwarg(model)
    with torch.inference_mode():
        warmup_peak = qwen.warmup_memory_gate(
            model,
            sample_manifest,
            token_stream,
            spec,
            logit_kwargs=logit_kwargs,
        )

    selected = shard_plan(plan, shard_index=args.shard_index)
    completed: list[dict[str, str]] = []
    skipped: list[str] = []
    started_at = qwen.e4.utc_now()
    with torch.inference_mode():
        for entry in selected:
            output = case_path(args.output_root, entry, args.shard_index)
            if output.exists():
                if not args.resume:
                    raise FileExistsError(output)
                existing = json.loads(output.read_text(encoding="utf-8"))
                validate_case(existing, entry, manifest)
                skipped.append(str(entry["case_id"]))
                completed.append(
                    {"case_id": str(entry["case_id"]), "sha256": canonicalized_sha256_file(output)}
                )
                continue
            payload = run_one_case(
                model,
                sample_manifest,
                token_stream,
                entry,
                spec,
                run_fingerprint=str(manifest["run_fingerprint"]),
                shard_index=args.shard_index,
                logit_kwargs=logit_kwargs,
            )
            qwen.e4.atomic_create_json(output, payload)
            completed.append(
                {"case_id": str(entry["case_id"]), "sha256": canonicalized_sha256_file(output)}
            )

    shard_payload = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "complete",
        "variant": spec.variant,
        "run_fingerprint": manifest["run_fingerprint"],
        "shard_index": args.shard_index,
        "num_shards": NUM_SHARDS,
        "planned_case_ids": [str(entry["case_id"]) for entry in selected],
        "completed_cases": completed,
        "resume_skipped_cases": skipped,
        "runtime": {
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda,
            "visible_gpu": gpu_name,
            "physical_gpu_index": args.physical_gpu_index,
            "cublas_workspace_config": cublas,
            "last_logit_forward_kwarg": logit_name,
            "manifest_sha256": canonicalized_sha256_file(manifest_path),
            "checkpoint_manifest_sha256": canonicalized_sha256_file(args.model_manifest),
            "gpu_preflight_path": preflight["path"],
            "gpu_preflight_sha256": preflight["sha256"],
            "warmup_peak_allocated_bytes_not_a_result": warmup_peak,
        },
        "started_at": started_at,
        "completed_at": qwen.e4.utc_now(),
    }
    shard_path = (
        args.output_root
        / "shards"
        / f"shard-{args.shard_index:03d}-of-{NUM_SHARDS:03d}.json"
    )
    qwen.e4.atomic_replace_json(shard_path, shard_payload)
    completion = finalize(
        args.output_root, manifest, plan, spec, require_complete=False
    )
    print(
        json.dumps(
            {
                "action": "ran_shard",
                "variant": spec.variant,
                "shard_index": args.shard_index,
                "completed_cases": len(completed),
                "finalized": completion is not None,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
