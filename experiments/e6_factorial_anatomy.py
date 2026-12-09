#!/usr/bin/env python3
"""Frozen-candidate E6 three-axis oracle interaction audit.

The CPU-only ``--prepare-only`` phase binds the immutable E5 SmolLM2 cases,
the 3 x 2 x 2 oracle grid, code, and environment evidence before a model can
be loaded.  GPU imports are deliberately lazy so preparation and evidence
validation do not require a CUDA/Transformers runtime.

E6 is causal anatomy, not a deployable repair.  Artifacts contain metric and
Boolean vectors plus hashes, never decoded text or token-ID arrays.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CASE_SCHEMA_VERSION = "e6-factorial-anatomy-case-v1"
RUN_SCHEMA_VERSION = "e6-factorial-anatomy-run-v1"
SHARD_SCHEMA_VERSION = "e6-factorial-anatomy-shard-v1"
COMPLETION_SCHEMA_VERSION = "e6-factorial-anatomy-completion-v1"
PROTOCOL_VERSION = "e6-factorial-oracle-interaction-v1.0"
PROTOCOL_SHA256 = "49921ed0c9d9fa3c4160c60db2216dbf222fc6b12210db6eea495e404fe4a8d5"

MODEL_ID = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
EXPECTED_TRANSFORMERS_VERSION = "5.14.1"
EXPECTED_TORCH_VERSION = "2.12.1+cu130"
EXPECTED_CUDA_RUNTIME = "13.0"
EXPECTED_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
PRIMARY_REGIME = "primary_n2048_l512"
N_TOKENS = 2_048
L_TOKENS = 512
MAPPED_TOKENS = L_TOKENS - 1
B_TOKENS = 64
SOURCE_START = 128
CONTENT_SEEDS = (11, 23, 47)
EXPECTED_CASES = 90
CASES_PER_SEED = 30
GREEDY_CASES_PER_SEED = 10
EXPECTED_LAYERS = 24
EXPECTED_KV_HEADS = 32
EXPECTED_HEAD_DIM = 64
NUM_SHARDS = 2

RAW_PATH = "tx_raw"
TOKEN_SCOPES = (("all", MAPPED_TOKENS), ("tail05", 26), ("tail15", 77))
LAYER_SCOPES = (("all", tuple(range(EXPECTED_LAYERS))), ("mid08_11", (8, 9, 10, 11)))
COMPONENT_SCOPES = ("both", "value")
TINY_PATH = "tokens_tail05__layers_mid08_11__component_value"
GOLD_PATH = "tokens_all__layers_all__component_both"

E5_ANCHORS = {
    RAW_PATH: "tx_raw",
    GOLD_PATH: "pf_split_gold",
    "tokens_all__layers_all__component_value": "raw_K_gold_V",
    "tokens_all__layers_mid08_11__component_both": "layers_08_11",
    "tokens_tail05__layers_all__component_both": "token_tail_q05",
    "tokens_tail15__layers_all__component_both": "token_tail_q15",
}

FROZEN_PARENT_FILES = {
    "e4_sample_manifest": (
        "results/e4/wikitext2_replay_sample_manifest.json",
        "a5c268fe349d038f70821bef051cc1a2114e06f2f8bcf74250014917ecd220e8",
    ),
    "e5_protocol": (
        "experiments/E5_PROTOCOL.md",
        "7132dc95374e4f7d61d5038058b6ecc501f3f4e5afdacd8c7ef3c65d2ef335a4",
    ),
    "e5_runner": (
        "experiments/e5_failure_anatomy.py",
        "ffe4b3e29e0419548a0de155713c57d46fc487e1a69543633cad58fafb0bb409",
    ),
    "e5_analyzer": (
        "experiments/e5_analyze.py",
        "a2e881a9f1457f05b81cb84d10d58c1015823e2fe05ea4632a14eafd6814cc04",
    ),
    "e5_manifest": (
        "results/raw/remote/e5/causal_patching_v1/manifest.json",
        "09c7c5fca56d6d4f0c85acb0880e646f4a27bee9ede3e6c338db96b22aa61206",
    ),
    "e5_completion": (
        "results/raw/remote/e5/causal_patching_v1/completion.json",
        "613efdea76c311e485ac27235131893e4529593ed81c907da26b7ce927fc1ff9",
    ),
    "e5_analysis": (
        "results/e5/causal_patching_v1/analysis.json",
        "5dd9e5111cd17dbd305021f49e4b7d199f40ffa4b93ce96d1a1b3a3a8eac0583",
    ),
}

FROZEN_LIVE_IMPORT_FILES = {
    "e1_oracle_benchmark": (
        "experiments/e1_oracle_benchmark.py",
        "87d5ea83b9a5405b11eccbcc29d760064823a7535d2c8321f5c850719d85655e",
    ),
    "e4_wikitext_replay": (
        "experiments/e4_wikitext_replay.py",
        "4f9db4747b4640227155304767f07c9514c24c66c2912a6c9f19f464206e3b2e",
    ),
    "e2_transplant_quality": (
        "experiments/e2_transplant_quality.py",
        "6fa31f546eca8cfb5b242260d0e7b78a6530a6bcf6a0631be91ba0a5c0f37b25",
    ),
    "distribution_metrics_helper": (
        "src/direct_kv/metrics.py",
        "31bce55004ce72a59f432f0832ef61617b08d86282f27672d7f1691d9c20ecad",
    ),
    "pinned_pip_freeze": (
        "results/environment/remote/pip_freeze.txt",
        "74339becbfbfd1125a2cbd7f43d6458df646b61ee985645bde2c31dba7aec8c6",
    ),
    "pinned_python_torch_environment": (
        "results/environment/remote/python_torch.txt",
        "dff3a52badf8aefe9fceac244324ba5c9c33163638e08fa084bdc090a2e1f7fb",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_utc_timestamp(value: Any, *, name: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise RuntimeError(f"{name} must be a UTC Z timestamp")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise RuntimeError(f"{name} is not a valid timestamp") from error
    if parsed.tzinfo != timezone.utc:
        raise RuntimeError(f"{name} must use UTC")
    return parsed


def resolve_project_path(path: Path) -> Path:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def atomic_create_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
    ) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def atomic_create_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def atomic_replace_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def path_id(token_scope: str, layer_scope: str, component: str) -> str:
    return f"tokens_{token_scope}__layers_{layer_scope}__component_{component}"


def intervention_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "path": RAW_PATH,
            "axis": "raw_control",
            "token_scope": "none",
            "layer_scope": "all",
            "components": "both",
            "oracle_fraction": 0.0,
        }
    ]
    for token_scope, token_count in TOKEN_SCOPES:
        for layer_scope, layers in LAYER_SCOPES:
            for component in COMPONENT_SCOPES:
                component_fraction = 1.0 if component == "both" else 0.5
                specs.append(
                    {
                        "path": path_id(token_scope, layer_scope, component),
                        "axis": "factorial_oracle",
                        "token_scope": token_scope,
                        "token_count": token_count,
                        "layer_scope": layer_scope,
                        "layer_indices": list(layers),
                        "components": component,
                        "oracle_fraction": (
                            token_count
                            / MAPPED_TOKENS
                            * len(layers)
                            / EXPECTED_LAYERS
                            * component_fraction
                        ),
                    }
                )
    names = [str(spec["path"]) for spec in specs]
    if len(names) != len(set(names)) or len(names) != 13:
        raise AssertionError("E6 requires exactly 13 unique ordered paths")
    tiny = next(spec for spec in specs if spec["path"] == TINY_PATH)
    expected = 26 / 511 * 4 / 24 * 0.5
    if not math.isclose(float(tiny["oracle_fraction"]), expected, abs_tol=1e-18):
        raise AssertionError("E6 tiny-cell fraction drifted")
    return specs


PATH_SPECS = tuple(intervention_specs())
PATH_IDS = tuple(str(spec["path"]) for spec in PATH_SPECS)


def expected_mask(spec: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...], str]:
    if spec["path"] == RAW_PATH:
        return (), tuple(range(EXPECTED_LAYERS)), "both"
    token_count = int(spec["token_count"])
    if spec["token_scope"] == "all":
        tokens = tuple(range(MAPPED_TOKENS))
    elif spec["token_scope"] in {"tail05", "tail15"}:
        tokens = tuple(range(MAPPED_TOKENS - token_count, MAPPED_TOKENS))
    else:  # pragma: no cover - frozen grid assertion
        raise AssertionError("unknown E6 token scope")
    layers = tuple(int(value) for value in spec["layer_indices"])
    return tokens, layers, str(spec["components"])


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def verify_parent_files() -> dict[str, str]:
    observed: dict[str, str] = {}
    for name, (relative, expected) in FROZEN_PARENT_FILES.items():
        path = PROJECT_ROOT / relative
        actual = canonicalized_sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen parent hash mismatch for {name}: expected {expected}, got {actual}"
            )
        observed[name] = actual
    for name, (relative, expected) in FROZEN_LIVE_IMPORT_FILES.items():
        path = PROJECT_ROOT / relative
        actual = canonicalized_sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen E6 live-import/environment hash mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )
        observed[name] = actual
    return observed


def _e5_case_path(sample: Mapping[str, Any]) -> Path:
    shard = int(sample["global_index"]) % NUM_SHARDS
    return (
        PROJECT_ROOT
        / "results/raw/remote/e5/causal_patching_v1"
        / f"shard_{shard:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"e5--{sample['sample_id']}.json"
    )


def _validate_e5_completion_payload(
    completion: Mapping[str, Any], e5_manifest: Mapping[str, Any]
) -> dict[str, dict[str, str]]:
    """Return an independently validated E5 completion-evidence map."""

    expected_identity = {
        "schema_version": "e5-failure-anatomy-completion-v1",
        "status": "complete",
        "run_fingerprint": e5_manifest.get("run_fingerprint"),
        "complete_cases": EXPECTED_CASES,
        "greedy_cases": 30,
        "e4_reproduction_all_exact": True,
        "full_gold_hybrid_all_equal_pf_split": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, expected in expected_identity.items():
        if completion.get(key) != expected:
            raise RuntimeError(f"frozen E5 completion identity differs: {key}")
    evidence = completion.get("case_evidence")
    if not isinstance(evidence, list) or len(evidence) != EXPECTED_CASES:
        raise RuntimeError("frozen E5 completion case evidence differs")
    by_case: dict[str, dict[str, str]] = {}
    for record in evidence:
        if not isinstance(record, Mapping) or set(record) != {
            "case_id",
            "path",
            "sha256",
        }:
            raise RuntimeError("frozen E5 completion evidence schema differs")
        case_id = str(record["case_id"])
        path = str(record["path"])
        digest = _validate_sha256(
            record["sha256"], name=f"e5_completion.{case_id}.sha256"
        )
        if case_id in by_case:
            raise RuntimeError("frozen E5 completion has duplicate case evidence")
        by_case[case_id] = {"case_id": case_id, "path": path, "sha256": digest}
    planned_ids = [str(item.get("case_id")) for item in e5_manifest.get("plan", [])]
    if len(planned_ids) != EXPECTED_CASES or set(by_case) != set(planned_ids):
        raise RuntimeError("frozen E5 completion evidence differs from its run plan")
    return by_case


def _validate_sha256(value: Any, *, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise RuntimeError(f"{name} is not a lowercase SHA-256")
    return value


def load_verified_sample_manifest(path: Path) -> dict[str, Any]:
    expected = FROZEN_PARENT_FILES["e4_sample_manifest"][1]
    if canonicalized_sha256_file(path) != expected:
        raise RuntimeError("E6 sample manifest differs from frozen E4/E5 evidence")
    manifest = _load_json(path)
    if manifest.get("schema_version") != "e4-wikitext2-replay-samples-v1":
        raise RuntimeError("E6 sample manifest schema differs")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_CASES:
        raise RuntimeError("E6 requires exactly the 90 frozen samples")
    return manifest


def primary_case_plan(sample_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    e5_manifest = _load_json(PROJECT_ROOT / FROZEN_PARENT_FILES["e5_manifest"][0])
    if e5_manifest.get("run_fingerprint") != (
        "60a1c48d849e9404dafd29296a4c6966bf46989d9b3e8b8788a268b7fe8f249b"
    ):
        raise RuntimeError("frozen E5 run fingerprint differs")
    e5_plan = e5_manifest.get("plan")
    if not isinstance(e5_plan, list) or len(e5_plan) != EXPECTED_CASES:
        raise RuntimeError("frozen E5 plan is malformed")
    e5_by_sample = {str(item["sample_id"]): item for item in e5_plan}
    if len(e5_by_sample) != EXPECTED_CASES:
        raise RuntimeError("frozen E5 plan has duplicate sample IDs")
    e5_completion = _load_json(
        PROJECT_ROOT / FROZEN_PARENT_FILES["e5_completion"][0]
    )
    completion_by_case = _validate_e5_completion_payload(e5_completion, e5_manifest)

    samples = sorted(sample_manifest["samples"], key=lambda item: item["global_index"])
    plan: list[dict[str, Any]] = []
    for expected_index, sample in enumerate(samples):
        if int(sample.get("global_index", -1)) != expected_index:
            raise RuntimeError("E6 sample global indices are not contiguous")
        sample_id = str(sample["sample_id"])
        parent_plan = e5_by_sample.get(sample_id)
        if parent_plan is None:
            raise RuntimeError(f"sample absent from frozen E5 plan: {sample_id}")
        expected_parent_case_id = f"e5--{sample_id}"
        if parent_plan.get("case_id") != expected_parent_case_id:
            raise RuntimeError("frozen E5 plan case ID differs")
        record = sample.get("regimes", {}).get(PRIMARY_REGIME)
        if not isinstance(record, Mapping) or (
            int(record.get("n", -1)),
            int(record.get("l", -1)),
            int(record.get("b", -1)),
        ) != (N_TOKENS, L_TOKENS, B_TOKENS):
            raise RuntimeError("E6 primary dimensions differ from frozen E5")
        if int(record.get("source_span_start_in_prefix", -1)) != SOURCE_START:
            raise RuntimeError("E6 source start differs from frozen E5")
        e5_path = _e5_case_path(sample)
        if not e5_path.is_file():
            raise FileNotFoundError(f"missing frozen E5 case: {e5_path}")
        e5_case = _load_json(e5_path)
        if (
            e5_case.get("case_id") != expected_parent_case_id
            or
            e5_case.get("sample_id") != sample_id
            or e5_case.get("global_index") != expected_index
            or e5_case.get("status") != "complete"
        ):
            raise RuntimeError("frozen E5 case identity differs")
        parent_relative = e5_path.relative_to(PROJECT_ROOT).as_posix()
        parent_sha256 = canonicalized_sha256_file(e5_path)
        completion_record = completion_by_case.get(expected_parent_case_id)
        if completion_record != {
            "case_id": expected_parent_case_id,
            "path": parent_relative,
            "sha256": parent_sha256,
        }:
            raise RuntimeError(
                "frozen E5 case identity/path/hash differs from E5 completion lineage"
            )
        run_greedy = bool(parent_plan.get("run_greedy_64"))
        if bool(e5_case.get("run_greedy_64")) != run_greedy:
            raise RuntimeError("frozen E5 greedy plan differs from its case")
        token_hashes = dict(record.get("token_hashes", {}))
        for name, digest in token_hashes.items():
            _validate_sha256(digest, name=f"{sample_id}.{name}")
        plan.append(
            {
                "case_id": f"e6--{sample_id}",
                "sample_id": sample_id,
                "global_index": expected_index,
                "content_seed": int(sample["content_seed"]),
                "regime": PRIMARY_REGIME,
                "run_greedy_64": run_greedy,
                "token_hashes": token_hashes,
                "e5_case": {
                    "case_id": expected_parent_case_id,
                    "path": parent_relative,
                    "sha256": parent_sha256,
                },
            }
        )
    counts = Counter(item["content_seed"] for item in plan)
    greedy_counts = Counter(
        item["content_seed"] for item in plan if item["run_greedy_64"]
    )
    if counts != Counter({seed: CASES_PER_SEED for seed in CONTENT_SEEDS}):
        raise RuntimeError("E6 content-seed strata differ from E5")
    if greedy_counts != Counter(
        {seed: GREEDY_CASES_PER_SEED for seed in CONTENT_SEEDS}
    ):
        raise RuntimeError("E6 greedy subset differs from E5")
    return plan


def provenance_hashes(config_path: Path, dataset_log: Path) -> dict[str, str]:
    parent = verify_parent_files()
    paths = {
        "e6_protocol": PROJECT_ROOT / "experiments/E6_PROTOCOL.md",
        "e6_runner": Path(__file__),
        "e6_analyzer": PROJECT_ROOT / "experiments/e6_analyze.py",
        "e6_runner_tests": PROJECT_ROOT / "tests/test_e6_factorial_anatomy.py",
        "e6_analyzer_tests": PROJECT_ROOT / "tests/test_e6_analyze.py",
        "intervention_helper": PROJECT_ROOT / "src/direct_kv/cache_interventions.py",
        "cache_helper": PROJECT_ROOT / "src/direct_kv/hf_qwen.py",
        "rope_helper": PROJECT_ROOT / "src/direct_kv/hf_rope.py",
        "model_config": config_path,
        "dataset_log": dataset_log,
        "model_manifest": PROJECT_ROOT
        / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    }
    observed = {name: canonicalized_sha256_file(path) for name, path in paths.items()}
    if observed["e6_protocol"] != PROTOCOL_SHA256:
        raise RuntimeError("E6 protocol hash differs from runner constant")
    e5_manifest = _load_json(PROJECT_ROOT / FROZEN_PARENT_FILES["e5_manifest"][0])
    e5_provenance = e5_manifest.get("provenance_sha256")
    if not isinstance(e5_provenance, Mapping):
        raise RuntimeError("frozen E5 manifest lacks provenance")
    crosswalk = {
        "intervention_helper": "intervention_helper",
        "cache_helper": "cache_helper",
        "rope_helper": "rope_helper",
        "model_config": "model_config",
        "dataset_log": "dataset_log",
        "model_manifest": "model_manifest",
    }
    for current_name, e5_name in crosswalk.items():
        if observed[current_name] != e5_provenance.get(e5_name):
            raise RuntimeError(
                f"current {current_name} differs from frozen E5 manifest provenance"
            )
    if parent["e4_wikitext_replay"] != e5_provenance.get("e4_runner"):
        raise RuntimeError("live E4 runner differs from frozen E5 provenance")
    return {**parent, **observed}


def build_fingerprint_payload(
    plan: Sequence[Mapping[str, Any]], provenance: Mapping[str, str]
) -> dict[str, Any]:
    greedy = [str(item["sample_id"]) for item in plan if item["run_greedy_64"]]
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "designed_after_e5_outcomes": True,
        "no_e6_model_outcomes_before_prepare": True,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dtype": "torch.bfloat16",
        "attention_implementation": "eager",
        "workload": {
            "regime": PRIMARY_REGIME,
            "n": N_TOKENS,
            "l": L_TOKENS,
            "mapped_tokens": MAPPED_TOKENS,
            "b": B_TOKENS,
            "source_start": SOURCE_START,
        },
        "num_shards": NUM_SHARDS,
        "shard_assignment": "sample_global_index modulo 2",
        "paths": list(PATH_SPECS),
        "e5_anchor_paths": dict(E5_ANCHORS),
        "plan": [dict(item) for item in plan],
        "greedy_subset": {
            "count": len(greedy),
            "sample_ids": greedy,
            "canonical_sha256": canonical_sha256(greedy),
            "identity": "exact frozen E5 greedy subset",
        },
        "statistics": {
            "cluster_unit": "complete case",
            "stratification": list(CONTENT_SEEDS),
            "bootstrap_resamples": 10_000,
            "bootstrap_seed": 20_260_726,
        },
        "oracle_causal_interaction_not_a_repair": True,
        "performance_claim_allowed": False,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "provenance_sha256": dict(provenance),
    }


def validate_prepared_manifest(
    manifest: Mapping[str, Any], fingerprint_payload: Mapping[str, Any]
) -> None:
    dynamic = {"run_fingerprint", "prepared_at", "status"}
    if set(manifest) != set(fingerprint_payload) | dynamic:
        raise RuntimeError("E6 prepared manifest schema differs")
    reconstructed = {key: manifest.get(key) for key in fingerprint_payload}
    if reconstructed != dict(fingerprint_payload):
        raise RuntimeError("E6 prepared manifest payload differs")
    if manifest.get("run_fingerprint") != canonical_sha256(fingerprint_payload):
        raise RuntimeError("E6 prepared manifest fingerprint differs")
    if manifest.get("status") != "prepared_before_e6_model_execution":
        raise RuntimeError("E6 prepared manifest status differs")
    parse_utc_timestamp(manifest.get("prepared_at"), name="manifest.prepared_at")


def ensure_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    payload = {
        **dict(fingerprint_payload),
        "run_fingerprint": canonical_sha256(fingerprint_payload),
        "prepared_at": utc_now(),
        "status": "prepared_before_e6_model_execution",
    }
    first_prepare = not path.exists()
    if first_prepare:
        if output_root.exists() and any(output_root.iterdir()):
            raise RuntimeError(
                "first E6 prepare requires an otherwise empty output root"
            )
        try:
            atomic_create_json(path, payload)
        except FileExistsError:
            pass
        unexpected = [candidate for candidate in output_root.iterdir() if candidate != path]
        if unexpected:
            raise RuntimeError("E6 output appeared concurrently during first prepare")
    existing = _load_json(path)
    validate_prepared_manifest(existing, fingerprint_payload)
    return existing, path


def require_prepared_manifest(
    output_root: Path, fingerprint_payload: Mapping[str, Any]
) -> tuple[dict[str, Any], Path]:
    path = output_root / "manifest.json"
    if not path.is_file():
        raise RuntimeError("run --prepare-only before any E6 model execution")
    manifest = _load_json(path)
    validate_prepared_manifest(manifest, fingerprint_payload)
    return manifest, path


def shard_plan(
    plan: Sequence[Mapping[str, Any]], *, shard_index: int, num_shards: int
) -> list[dict[str, Any]]:
    if num_shards != NUM_SHARDS or shard_index not in (0, 1):
        raise ValueError("reportable E6 requires exactly two shards")
    return [
        dict(item)
        for item in plan
        if int(item["global_index"]) % NUM_SHARDS == shard_index
    ]


def case_artifact_path(
    output_root: Path, entry: Mapping[str, Any], *, shard_index: int
) -> Path:
    return (
        output_root
        / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
        / "cases"
        / f"{entry['case_id']}.json"
    )


def _require_boolean_vector(value: Any, *, name: str) -> list[bool]:
    if (
        not isinstance(value, list)
        or len(value) != B_TOKENS
        or any(not isinstance(item, bool) for item in value)
    ):
        raise RuntimeError(f"{name} must contain exactly 64 Booleans")
    return value


def _require_numeric_vector(value: Any, *, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != B_TOKENS:
        raise RuntimeError(f"{name} must contain exactly 64 numbers")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise RuntimeError(f"{name} contains a non-numeric value")
        number = float(item)
        if not math.isfinite(number):
            raise RuntimeError(f"{name} contains a non-finite value")
        result.append(number)
    return result


def _require_finite_number(
    value: Any, *, name: str, minimum: float | None = None, maximum: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise RuntimeError(f"{name} is below its valid range")
    if maximum is not None and result > maximum:
        raise RuntimeError(f"{name} is above its valid range")
    return result


def _validate_tensor_error(
    value: Any, *, name: str, expected_shape: Sequence[int] | None = None
) -> None:
    expected_keys = {
        "shape",
        "dtype",
        "max_abs",
        "mean_abs",
        "relative_l2",
        "cosine_error",
        "actual_finite",
        "expected_finite",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise RuntimeError(f"{name} tensor-error schema differs")
    shape = value["shape"]
    if (
        not isinstance(shape, list)
        or not shape
        or any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in shape)
    ):
        raise RuntimeError(f"{name} tensor shape differs")
    if expected_shape is not None and list(shape) != list(expected_shape):
        raise RuntimeError(f"{name} tensor shape differs")
    if value["dtype"] != "torch.bfloat16":
        raise RuntimeError(f"{name} tensor dtype differs")
    if value["actual_finite"] is not True or value["expected_finite"] is not True:
        raise RuntimeError(f"{name} tensor finiteness gate failed")
    for metric in ("max_abs", "mean_abs", "relative_l2"):
        _require_finite_number(value[metric], name=f"{name}.{metric}", minimum=0.0)
    _require_finite_number(value["cosine_error"], name=f"{name}.cosine_error")


def _validate_boundary_logits(value: Any, *, name: str) -> None:
    expected_keys = {
        "kl_nats",
        "js_nats",
        "total_variation",
        "top1_agreement",
        "top5_set_agreement",
        "candidate_vs_gold_tensor",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise RuntimeError(f"{name} boundary-logits schema differs")
    _require_finite_number(value["kl_nats"], name=f"{name}.kl_nats", minimum=0.0)
    _require_finite_number(value["js_nats"], name=f"{name}.js_nats", minimum=0.0)
    _require_finite_number(
        value["total_variation"], name=f"{name}.total_variation", minimum=0.0, maximum=1.0
    )
    _require_finite_number(
        value["top1_agreement"], name=f"{name}.top1_agreement", minimum=0.0, maximum=1.0
    )
    _require_finite_number(
        value["top5_set_agreement"],
        name=f"{name}.top5_set_agreement",
        minimum=0.0,
        maximum=1.0,
    )
    tensor = value["candidate_vs_gold_tensor"]
    _validate_tensor_error(tensor, name=f"{name}.candidate_vs_gold_tensor")
    if tensor["shape"][0] != 1 or len(tensor["shape"]) != 2:
        raise RuntimeError(f"{name} logits tensor shape differs")


def _validate_sequence_comparison(value: Any, *, name: str) -> None:
    expected_keys = {
        "exact_match",
        "token_agreement",
        "token_agreement_rate",
        "first_mismatch",
    }
    if not isinstance(value, Mapping) or set(value) != expected_keys:
        raise RuntimeError(f"{name} sequence-comparison schema differs")
    agreement = _require_boolean_vector(
        value["token_agreement"], name=f"{name}.token_agreement"
    )
    if value["exact_match"] != all(agreement):
        raise RuntimeError(f"{name}.exact_match is inconsistent")
    expected_rate = sum(agreement) / B_TOKENS
    if not math.isclose(
        _require_finite_number(
            value["token_agreement_rate"],
            name=f"{name}.token_agreement_rate",
            minimum=0.0,
            maximum=1.0,
        ),
        expected_rate,
        abs_tol=1e-15,
    ):
        raise RuntimeError(f"{name}.token_agreement_rate is inconsistent")
    expected_first = next(
        (index for index, agrees in enumerate(agreement) if not agrees), None
    )
    if value["first_mismatch"] != expected_first:
        raise RuntimeError(f"{name}.first_mismatch is inconsistent")


def _require_finite_tree(value: Any, *, name: str) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _require_finite_tree(child, name=f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _require_finite_tree(child, name=f"{name}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"{name} contains a non-finite value")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise RuntimeError(f"{name} contains an unsupported value")


def assert_public_payload(value: Any, *, key_path: tuple[str, ...] = ()) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            lowered = str(key).lower()
            id_markers = {
                "token",
                "prediction",
                "candidate",
                "gold",
                "corpus",
                "input",
                "output",
                "source",
                "target",
                "continuation",
                "span",
            }
            pieces = set(lowered.replace("-", "_").split("_"))
            sensitive_id_array = (
                lowered == "ids" or lowered.endswith("_ids")
            ) and bool(pieces & id_markers)
            if sensitive_id_array or lowered in {
                "token_ids",
                "prediction_ids",
                "prediction_token_ids",
                "gold_token_ids",
            }:
                raise RuntimeError(
                    f"forbidden token-ID field: {'.'.join(key_path + (str(key),))}"
                )
            if lowered in {"decoded_text", "corpus_text", "raw_text", "source_text"}:
                raise RuntimeError(
                    f"forbidden text field: {'.'.join(key_path + (str(key),))}"
                )
            assert_public_payload(child, key_path=key_path + (str(key),))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_public_payload(child, key_path=key_path + (str(index),))


def _validate_budget(value: Any, spec: Mapping[str, Any]) -> None:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"path {spec['path']} lacks oracle-state budget")
    expected_keys = {
        "total_tokens",
        "selected_tokens",
        "selected_token_indices",
        "token_fraction",
        "total_layers",
        "selected_layers",
        "selected_layer_indices",
        "layer_fraction",
        "components",
        "selected_component_count",
        "logical_restored_elements",
        "logical_total_segment_elements",
        "restored_element_fraction",
        "logical_restored_bytes",
        "logical_total_segment_bytes",
        "restored_byte_fraction",
        "accounting_scope",
    }
    if spec["path"] not in {RAW_PATH, GOLD_PATH}:
        expected_keys.add("selected_token_indices_sha256")
    if set(value) != expected_keys:
        raise RuntimeError(f"path {spec['path']} budget schema differs")
    tokens, layers, components = expected_mask(spec)
    if value["selected_token_indices"] != list(tokens):
        raise RuntimeError(f"path {spec['path']} token mask differs")
    if value["selected_layer_indices"] != list(layers):
        raise RuntimeError(f"path {spec['path']} layer mask differs")
    if value["components"] != components:
        raise RuntimeError(f"path {spec['path']} component mask differs")
    component_count = 2 if components == "both" else 1
    total = 2 * EXPECTED_LAYERS * EXPECTED_KV_HEADS * EXPECTED_HEAD_DIM * MAPPED_TOKENS
    restored = (
        len(tokens)
        * len(layers)
        * component_count
        * EXPECTED_KV_HEADS
        * EXPECTED_HEAD_DIM
    )
    exact = {
        "total_tokens": MAPPED_TOKENS,
        "selected_tokens": len(tokens),
        "total_layers": EXPECTED_LAYERS,
        "selected_layers": len(layers),
        "selected_component_count": component_count,
        "logical_restored_elements": restored,
        "logical_total_segment_elements": total,
        "logical_restored_bytes": 2 * restored,
        "logical_total_segment_bytes": 2 * total,
    }
    for key, expected in exact.items():
        if value.get(key) != expected:
            raise RuntimeError(f"path {spec['path']} invalid budget field {key}")
    fractions = {
        "token_fraction": len(tokens) / MAPPED_TOKENS,
        "layer_fraction": len(layers) / EXPECTED_LAYERS,
        "restored_element_fraction": restored / total,
        "restored_byte_fraction": restored / total,
    }
    for key, expected in fractions.items():
        if not math.isclose(float(value.get(key)), expected, abs_tol=1e-15):
            raise RuntimeError(f"path {spec['path']} invalid budget fraction {key}")
    if value["accounting_scope"] != (
        "logical overwritten tensor payload; not recomputation cost or measured traffic"
    ):
        raise RuntimeError(f"path {spec['path']} budget accounting differs")
    if spec["path"] not in {RAW_PATH, GOLD_PATH} and value[
        "selected_token_indices_sha256"
    ] != (
        canonical_sha256(list(tokens))
    ):
        raise RuntimeError(f"path {spec['path']} token-mask hash differs")


def _validate_path_result(value: Any, spec: Mapping[str, Any], *, run_greedy: bool) -> None:
    path = str(spec["path"])
    if not isinstance(value, Mapping) or set(value) != {
        "boundary_logits_vs_pf_split",
        "boundary_cache_vs_pf_split",
        "continuation",
        "oracle_state_budget",
        "greedy_64",
    }:
        raise RuntimeError(f"path {path} result schema differs")
    _validate_boundary_logits(
        value["boundary_logits_vs_pf_split"], name=f"path {path}"
    )
    boundary = value["boundary_cache_vs_pf_split"]
    if (
        not isinstance(boundary, Mapping)
        or set(boundary) != {"position", "layers"}
        or boundary.get("position") != N_TOKENS + MAPPED_TOKENS
        or not isinstance(boundary.get("layers"), list)
        or len(boundary["layers"]) != EXPECTED_LAYERS
    ):
        raise RuntimeError(f"path {path} boundary-cache metrics differ")
    for layer_index, layer in enumerate(boundary["layers"]):
        if (
            not isinstance(layer, Mapping)
            or set(layer) != {"layer", "key", "value"}
            or layer["layer"] != layer_index
        ):
            raise RuntimeError(f"path {path} boundary-cache layer schema differs")
        expected_shape = [1, EXPECTED_KV_HEADS, 1, EXPECTED_HEAD_DIM]
        _validate_tensor_error(
            layer["key"], name=f"path {path}.layer{layer_index}.key", expected_shape=expected_shape
        )
        _validate_tensor_error(
            layer["value"],
            name=f"path {path}.layer{layer_index}.value",
            expected_shape=expected_shape,
        )
    continuation = value["continuation"]
    if (
        not isinstance(continuation, Mapping)
        or set(continuation)
        != {"horizon", "gold", "candidate", "gold_vs_candidate", "b0", "b1_to_b63"}
        or continuation.get("horizon") != B_TOKENS
    ):
        raise RuntimeError(f"path {path} continuation metrics differ")
    role_vectors: dict[str, tuple[list[bool], list[float]]] = {}
    for role in ("gold", "candidate"):
        metrics = continuation.get(role)
        if not isinstance(metrics, Mapping) or set(metrics) != {
            "corpus_top1_correct",
            "corpus_nll_nats",
        }:
            raise RuntimeError(f"path {path} lacks {role} metrics")
        correctness = _require_boolean_vector(
            metrics.get("corpus_top1_correct"), name=f"{path}.{role}.correct"
        )
        nll = _require_numeric_vector(
            metrics.get("corpus_nll_nats"), name=f"{path}.{role}.nll"
        )
        role_vectors[role] = (correctness, nll)
    paired = continuation.get("gold_vs_candidate")
    if not isinstance(paired, Mapping) or set(paired) != {
        "kl_pf_to_tx_nats",
        "js_nats",
        "total_variation",
        "top1_agreement",
    }:
        raise RuntimeError(f"path {path} paired metrics differ")
    _require_boolean_vector(paired.get("top1_agreement"), name=f"{path}.agreement")
    paired_vectors: dict[str, list[float]] = {}
    for metric in ("kl_pf_to_tx_nats", "js_nats", "total_variation"):
        paired_vectors[metric] = _require_numeric_vector(
            paired.get(metric), name=f"{path}.{metric}"
        )
    candidate_correct, candidate_nll = role_vectors["candidate"]
    for label, selection, token_count in (
        ("b0", slice(0, 1), 1),
        ("b1_to_b63", slice(1, B_TOKENS), B_TOKENS - 1),
    ):
        summary = continuation[label]
        if not isinstance(summary, Mapping) or set(summary) != {
            "tokens",
            "candidate_accuracy",
            "candidate_mean_nll_nats",
            "mean_kl_gold_to_candidate_nats",
        }:
            raise RuntimeError(f"path {path} {label} summary schema differs")
        if summary["tokens"] != token_count:
            raise RuntimeError(f"path {path} {label} token count differs")
        expected_values = {
            "candidate_accuracy": sum(candidate_correct[selection]) / token_count,
            "candidate_mean_nll_nats": sum(candidate_nll[selection]) / token_count,
            "mean_kl_gold_to_candidate_nats": (
                sum(paired_vectors["kl_pf_to_tx_nats"][selection]) / token_count
            ),
        }
        for metric, expected in expected_values.items():
            actual = _require_finite_number(
                summary[metric], name=f"path {path}.{label}.{metric}"
            )
            if not math.isclose(actual, expected, abs_tol=1e-12):
                raise RuntimeError(f"path {path} {label} summary is inconsistent")
    greedy = value["greedy_64"]
    if run_greedy:
        if not isinstance(greedy, Mapping) or set(greedy) != {
            "candidate_sha256",
            "gold_sha256",
            "candidate_vs_gold",
            "candidate_vs_corpus",
        }:
            raise RuntimeError(f"path {path} greedy schema differs")
        for key in ("candidate_sha256", "gold_sha256"):
            _validate_sha256(greedy[key], name=f"{path}.{key}")
        for comparison_name in ("candidate_vs_gold", "candidate_vs_corpus"):
            _validate_sequence_comparison(
                greedy[comparison_name], name=f"path {path}.{comparison_name}"
            )
    elif greedy is not None:
        raise RuntimeError(f"path {path} has out-of-plan greedy output")
    _validate_budget(value["oracle_state_budget"], spec)
    _require_finite_tree(value, name=f"paths.{path}")


def _load_bound_e5_case(entry: Mapping[str, Any]) -> dict[str, Any]:
    evidence = entry["e5_case"]
    path = PROJECT_ROOT / str(evidence["path"])
    if canonicalized_sha256_file(path) != evidence["sha256"]:
        raise RuntimeError(f"frozen E5 case changed: {entry['sample_id']}")
    payload = _load_json(path)
    if (
        payload.get("case_id") != evidence["case_id"]
        or payload.get("sample_id") != entry["sample_id"]
    ):
        raise RuntimeError("bound E5 case sample identity differs")
    return payload


def anchor_reproduction(
    paths: Mapping[str, Any], e5_case: Mapping[str, Any], *, run_greedy: bool
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    e5_paths = e5_case.get("paths")
    if not isinstance(e5_paths, Mapping):
        raise RuntimeError("bound E5 case lacks paths")
    for e6_path, e5_path in E5_ANCHORS.items():
        current = paths[e6_path]
        parent = e5_paths[e5_path]
        scientific_result_exact = current == parent
        current_sha256 = canonical_sha256(current)
        parent_sha256 = canonical_sha256(parent)
        if not scientific_result_exact or current_sha256 != parent_sha256:
            raise RuntimeError(
                f"E6 path {e6_path} failed full frozen E5 scientific-result anchor reproduction"
            )
        result[e6_path] = {
            "e5_path": e5_path,
            "privacy_safe_scientific_result_exact": True,
            "boundary_logits_exact": True,
            "boundary_cache_exact": True,
            "continuation_exact": True,
            "greedy_record_exact_or_both_null": True,
            "oracle_state_budget_exact": True,
            "e6_result_canonical_sha256": current_sha256,
            "e5_result_canonical_sha256": parent_sha256,
        }
    return result


def validate_existing_case(
    payload: Mapping[str, Any],
    entry: Mapping[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
) -> None:
    expected = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "oracle_causal_interaction_not_a_deployable_repair": True,
        "run_greedy_64": bool(entry["run_greedy_64"]),
        "token_hashes": entry["token_hashes"],
        "path_order": list(PATH_IDS),
        "full_gold_hybrid_equals_pf_split": True,
        "immutable_segments_unchanged_across_conditions": True,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"existing E6 case identity differs: {key}")
    allowed = set(expected) | {
        "e5_case",
        "e5_anchor_reproduction",
        "paths",
        "instrumented_wall_seconds_not_a_performance_metric",
        "completed_at",
    }
    if set(payload) != allowed:
        raise RuntimeError("existing E6 case top-level schema differs")
    parse_utc_timestamp(payload.get("completed_at"), name="case.completed_at")
    _require_finite_number(
        payload.get("instrumented_wall_seconds_not_a_performance_metric"),
        name="case.instrumented_wall_seconds_not_a_performance_metric",
        minimum=0.0,
    )
    if payload.get("e5_case") != entry["e5_case"]:
        raise RuntimeError("existing E6 case parent evidence differs")
    paths = payload.get("paths")
    if not isinstance(paths, Mapping) or set(paths) != set(PATH_IDS):
        raise RuntimeError("existing E6 case path grid differs")
    for spec in PATH_SPECS:
        _validate_path_result(
            paths[str(spec["path"])], spec, run_greedy=bool(entry["run_greedy_64"])
        )
    e5_case = _load_bound_e5_case(entry)
    reproduction = anchor_reproduction(
        paths, e5_case, run_greedy=bool(entry["run_greedy_64"])
    )
    if payload.get("e5_anchor_reproduction") != reproduction:
        raise RuntimeError("stored E5 anchor reproduction record differs")
    assert_public_payload(payload)


def _runtime_imports() -> dict[str, Any]:
    """Import CUDA/Transformers-dependent modules only after manifest validation."""

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import e1_oracle_benchmark as e1
    import e4_wikitext_replay as e4
    import e5_failure_anatomy as e5
    from direct_kv.hf_qwen import cache_sequence_length, clone_dynamic_cache
    from direct_kv.hf_rope import native_rotary_cos_sin, rotary_family

    return {
        "torch": torch,
        "transformers": transformers,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "e1": e1,
        "e4": e4,
        "e5": e5,
        "cache_sequence_length": cache_sequence_length,
        "clone_dynamic_cache": clone_dynamic_cache,
        "native_rotary_cos_sin": native_rotary_cos_sin,
        "rotary_family": rotary_family,
    }


def run_one_case(
    runtime: Mapping[str, Any],
    model: Any,
    sample_manifest: Mapping[str, Any],
    token_stream: Sequence[int],
    entry: Mapping[str, Any],
    *,
    run_fingerprint: str,
    shard_index: int,
    logit_kwargs: Mapping[str, int],
) -> dict[str, Any]:
    torch = runtime["torch"]
    e1 = runtime["e1"]
    e4 = runtime["e4"]
    e5 = runtime["e5"]
    clone_dynamic_cache = runtime["clone_dynamic_cache"]
    started = time.perf_counter()

    sample = e4.find_sample(sample_manifest, entry["sample_id"])
    rebuilt = e4.reconstruct_regime_tokens(token_stream, sample, PRIMARY_REGIME)
    prefix_ids = torch.tensor([rebuilt["target_prefix"]], device="cuda:0", dtype=torch.long)
    span_ids = torch.tensor([rebuilt["A"]], device="cuda:0", dtype=torch.long)
    continuation_ids = torch.tensor([rebuilt["B"]], device="cuda:0", dtype=torch.long)
    boundary_ids = span_ids[:, -1:]

    prefix_output = model(input_ids=prefix_ids, use_cache=True, **logit_kwargs)
    prefix_cache = prefix_output.past_key_values
    if runtime["cache_sequence_length"](prefix_cache) != N_TOKENS:
        raise RuntimeError("E6 target-prefix cache length differs")
    source_layers = e1._extract_prefix_layers(prefix_cache)  # pylint: disable=protected-access
    pf_body = model(
        input_ids=span_ids[:, :-1],
        past_key_values=clone_dynamic_cache(prefix_cache),
        use_cache=True,
        **logit_kwargs,
    )
    gold_segment = e5._slice_segment(  # pylint: disable=protected-access
        pf_body.past_key_values, N_TOKENS, N_TOKENS + MAPPED_TOKENS
    )
    pf_split = model(
        input_ids=boundary_ids,
        past_key_values=clone_dynamic_cache(pf_body.past_key_values),
        use_cache=True,
        **logit_kwargs,
    )
    raw_segment = e1._map_source_segment(  # pylint: disable=protected-access
        model=model,
        source_layers=source_layers,
        source_start=SOURCE_START,
        target_start=N_TOKENS,
        length=MAPPED_TOKENS,
        qwen2_rotary_cos_sin=runtime["native_rotary_cos_sin"],
        remap_post_rope_keys=e4.remap_post_rope_keys,
        finish_phase=lambda _name: None,
    )
    raw_snapshot = tuple((key.clone(), value.clone()) for key, value in raw_segment)
    gold_snapshot = tuple((key.clone(), value.clone()) for key, value in gold_segment)
    raw_cache = e5._append_segment(prefix_cache, raw_segment)  # pylint: disable=protected-access
    tx_raw = model(
        input_ids=boundary_ids,
        past_key_values=raw_cache,
        use_cache=True,
        **logit_kwargs,
    )
    gold_teacher_logits = e5._teacher_logits(  # pylint: disable=protected-access
        model, pf_split, continuation_ids
    )
    gold_greedy = (
        e4.greedy_continuation_64(model, pf_split, logit_kwargs=dict(logit_kwargs))
        if entry["run_greedy_64"]
        else None
    )

    paths: dict[str, Any] = {}
    raw_budget = e5.restoration_budget(
        raw_segment,
        token_indices=(),
        layer_indices=tuple(range(EXPECTED_LAYERS)),
        components="both",
    )
    paths[RAW_PATH] = e5._evaluate_path(  # pylint: disable=protected-access
        model,
        tx_raw,
        pf_split,
        gold_teacher_logits,
        continuation_ids,
        run_greedy=bool(entry["run_greedy_64"]),
        gold_greedy=gold_greedy,
        logit_kwargs=dict(logit_kwargs),
        budget=raw_budget,
    )

    full_gold_exact = False
    for spec in PATH_SPECS[1:]:
        tokens, layers, components = expected_mask(spec)
        output, budget = e5._build_hybrid_output(  # pylint: disable=protected-access
            model,
            prefix_cache,
            boundary_ids,
            raw_segment,
            gold_segment,
            token_indices=tokens,
            layer_indices=layers,
            components=components,
            logit_kwargs=dict(logit_kwargs),
        )
        if spec["path"] != GOLD_PATH:
            budget["selected_token_indices_sha256"] = canonical_sha256(list(tokens))
        if spec["path"] == GOLD_PATH:
            full_gold_exact = torch.equal(output.logits, pf_split.logits) and all(
                torch.equal(left, right)
                for left_pair, right_pair in zip(
                    e5.dynamic_cache_to_tensors(output.past_key_values),
                    e5.dynamic_cache_to_tensors(pf_split.past_key_values),
                    strict=True,
                )
                for left, right in zip(left_pair, right_pair, strict=True)
            )
            if not full_gold_exact:
                raise RuntimeError("E6 full-gold hybrid differs from PF-split")
        paths[str(spec["path"])] = e5._evaluate_path(  # pylint: disable=protected-access
            model,
            output,
            pf_split,
            gold_teacher_logits,
            continuation_ids,
            run_greedy=bool(entry["run_greedy_64"]),
            gold_greedy=gold_greedy,
            logit_kwargs=dict(logit_kwargs),
            budget=budget,
        )
        del output

    if tuple(paths) != PATH_IDS:
        raise RuntimeError("E6 path execution order differs from frozen grid")
    if not e5._segment_unchanged(  # pylint: disable=protected-access
        raw_segment, raw_snapshot
    ) or not e5._segment_unchanged(gold_segment, gold_snapshot):  # pylint: disable=protected-access
        raise RuntimeError("E6 intervention mutated immutable raw/gold state")
    e5_case = _load_bound_e5_case(entry)
    reproduction = anchor_reproduction(
        paths, e5_case, run_greedy=bool(entry["run_greedy_64"])
    )
    payload = {
        "schema_version": CASE_SCHEMA_VERSION,
        "status": "complete",
        "case_id": entry["case_id"],
        "sample_id": entry["sample_id"],
        "global_index": entry["global_index"],
        "content_seed": entry["content_seed"],
        "regime": PRIMARY_REGIME,
        "n": N_TOKENS,
        "l": L_TOKENS,
        "b": B_TOKENS,
        "run_fingerprint": run_fingerprint,
        "protocol_sha256": PROTOCOL_SHA256,
        "shard": {"index": shard_index, "count": NUM_SHARDS},
        "oracle_address": True,
        "oracle_causal_interaction_not_a_deployable_repair": True,
        "run_greedy_64": bool(entry["run_greedy_64"]),
        "token_hashes": entry["token_hashes"],
        "path_order": list(PATH_IDS),
        "e5_case": entry["e5_case"],
        "e5_anchor_reproduction": reproduction,
        "full_gold_hybrid_equals_pf_split": full_gold_exact,
        "immutable_segments_unchanged_across_conditions": True,
        "paths": paths,
        "instrumented_wall_seconds_not_a_performance_metric": float(
            time.perf_counter() - started
        ),
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    assert_public_payload(payload)
    del (
        prefix_output,
        prefix_cache,
        source_layers,
        pf_body,
        pf_split,
        raw_cache,
        tx_raw,
        gold_teacher_logits,
        gold_greedy,
        prefix_ids,
        span_ids,
        continuation_ids,
        boundary_ids,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _resolve_public_output_path(output_root: Path, public_path: str) -> Path:
    project_candidate = (PROJECT_ROOT / public_path).resolve()
    if public_path.startswith("results/"):
        return project_candidate
    return (output_root / public_path).resolve()


def _validate_shard_manifest(
    value: Mapping[str, Any],
    manifest: Mapping[str, Any],
    output_root: Path,
    *,
    shard_index: int,
    allow_running: bool,
    allow_retryable_failures: bool = False,
) -> dict[str, str] | None:
    planned_entries = [
        item
        for item in manifest["plan"]
        if int(item["global_index"]) % NUM_SHARDS == shard_index
    ]
    planned = [str(item["case_id"]) for item in planned_entries]
    planned_by_id = {str(item["case_id"]): item for item in planned_entries}
    expected = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "run_fingerprint": manifest["run_fingerprint"],
        "shard_index": shard_index,
        "num_shards": NUM_SHARDS,
        "planned_case_ids": planned,
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise RuntimeError(f"E6 shard identity differs: {key}")
    base_keys = {
        "schema_version",
        "status",
        "run_fingerprint",
        "shard_index",
        "num_shards",
        "planned_case_ids",
        "completed_cases",
        "resume_skipped_cases",
        "failures",
        "failure_history",
        "attempt_index",
        "attempt_history",
        "runtime",
        "started_at",
        "attempt_started_at",
    }
    optional_keys = {
        "resumed_from_shard_sha256",
        "prior_recorded_case_hashes",
        "completed_at",
        "attempt_finished_at",
    }
    if not base_keys <= set(value) or set(value) - base_keys - optional_keys:
        raise RuntimeError("E6 shard top-level schema differs")
    prepared_at = parse_utc_timestamp(
        manifest.get("prepared_at"), name="manifest.prepared_at"
    )
    started_at = parse_utc_timestamp(value.get("started_at"), name="shard.started_at")
    if started_at < prepared_at:
        raise RuntimeError("E6 shard started before its prepared manifest")
    attempt_index = value.get("attempt_index")
    if isinstance(attempt_index, bool) or not isinstance(attempt_index, int) or attempt_index < 0:
        raise RuntimeError("E6 shard attempt index differs")
    attempt_started_at = parse_utc_timestamp(
        value.get("attempt_started_at"), name="shard.attempt_started_at"
    )
    if attempt_started_at < started_at:
        raise RuntimeError("E6 shard attempt predates the shard audit chain")
    completed_at: datetime | None = None
    if "completed_at" in value and (
        not isinstance(value["completed_at"], str) or not value["completed_at"]
    ):
        raise RuntimeError("E6 shard completion timestamp differs")
    if "completed_at" in value:
        completed_at = parse_utc_timestamp(
            value["completed_at"], name="shard.completed_at"
        )
        if completed_at < started_at:
            raise RuntimeError("E6 shard completed before it started")
    attempt_finished_at: datetime | None = None
    if "attempt_finished_at" in value:
        attempt_finished_at = parse_utc_timestamp(
            value["attempt_finished_at"], name="shard.attempt_finished_at"
        )
        if attempt_finished_at < attempt_started_at:
            raise RuntimeError("E6 shard attempt finished before it started")
    if "resumed_from_shard_sha256" in value:
        _validate_sha256(
            value["resumed_from_shard_sha256"], name="shard.resumed_from_sha256"
        )

    runtime = value.get("runtime")
    expected_runtime_keys = {
        "python",
        "torch",
        "transformers",
        "cuda_runtime",
        "visible_gpu",
        "physical_gpu_index",
        "cuda_visible_devices",
        "cublas_workspace_config",
        "last_logit_forward_kwarg",
        "manifest_sha256",
        "gpu_guard_preflight",
    }
    if not isinstance(runtime, Mapping) or set(runtime) != expected_runtime_keys:
        raise RuntimeError("E6 shard runtime schema differs")
    runtime_identity = {
        "torch": EXPECTED_TORCH_VERSION,
        "transformers": EXPECTED_TRANSFORMERS_VERSION,
        "cuda_runtime": EXPECTED_CUDA_RUNTIME,
        "physical_gpu_index": shard_index,
        "cuda_visible_devices": str(shard_index),
        "cublas_workspace_config": EXPECTED_CUBLAS_WORKSPACE_CONFIG,
        "last_logit_forward_kwarg": "logits_to_keep",
        "manifest_sha256": canonicalized_sha256_file(output_root / "manifest.json"),
    }
    for key, expected_value in runtime_identity.items():
        if runtime.get(key) != expected_value:
            raise RuntimeError(f"E6 shard runtime identity differs: {key}")
    if not isinstance(runtime.get("python"), str) or not runtime["python"].startswith(
        "3.12.3 "
    ):
        raise RuntimeError("E6 shard Python runtime differs")
    if runtime.get("visible_gpu") != (
        "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
    ):
        raise RuntimeError("E6 shard GPU identity differs")
    preflight = runtime.get("gpu_guard_preflight")
    if not isinstance(preflight, Mapping) or set(preflight) != {"path", "sha256"}:
        raise RuntimeError("E6 shard GPU preflight schema differs")
    preflight_path = PROJECT_ROOT / str(preflight["path"])
    expected_preflight_prefix = "results/environment/remote/preflight/"
    if (
        not str(preflight["path"]).startswith(expected_preflight_prefix)
        or not str(preflight["path"]).endswith(f"_gpu{shard_index}.txt")
        or not preflight_path.is_file()
    ):
        raise RuntimeError("E6 shard GPU preflight path differs")
    preflight_sha256 = _validate_sha256(
        preflight["sha256"], name="shard.gpu_guard_preflight.sha256"
    )
    if canonicalized_sha256_file(preflight_path) != preflight_sha256:
        raise RuntimeError("E6 shard GPU preflight hash differs")
    preflight_text = preflight_path.read_text(encoding="utf-8")
    if (
        f"selected_physical_gpu={shard_index}" not in preflight_text
        or "preexisting_compute_process_count=0" not in preflight_text
    ):
        raise RuntimeError("E6 shard GPU preflight idle/identity gate differs")

    attempt_history = value.get("attempt_history")
    if not isinstance(attempt_history, list) or len(attempt_history) != attempt_index:
        raise RuntimeError("E6 shard attempt-history length differs")
    for expected_attempt, record in enumerate(attempt_history):
        if not isinstance(record, Mapping) or set(record) != {
            "attempt_index",
            "status",
            "path",
            "sha256",
        }:
            raise RuntimeError("E6 shard attempt-history schema differs")
        if record["attempt_index"] != expected_attempt or record["status"] not in {
            "running",
            "retryable_failed",
        }:
            raise RuntimeError("E6 shard attempt-history identity differs")
        archive_path = (
            output_root
            / "shards/history"
            / f"shard-{shard_index:03d}"
            / f"attempt-{expected_attempt:03d}.json"
        )
        if record["path"] != public_case_evidence_path(output_root, archive_path):
            raise RuntimeError("E6 shard attempt-history path differs")
        archive_sha256 = _validate_sha256(
            record["sha256"], name=f"shard.attempt_history.{expected_attempt}.sha256"
        )
        if not archive_path.is_file() or canonicalized_sha256_file(archive_path) != archive_sha256:
            raise RuntimeError("E6 shard archived attempt differs from physical evidence")
        archived = _load_json(archive_path)
        if (
            archived.get("attempt_index") != expected_attempt
            or archived.get("status") != record["status"]
            or archived.get("run_fingerprint") != manifest["run_fingerprint"]
            or archived.get("shard_index") != shard_index
        ):
            raise RuntimeError("E6 shard archived attempt payload identity differs")
    if attempt_index == 0:
        if "resumed_from_shard_sha256" in value or "prior_recorded_case_hashes" in value:
            raise RuntimeError("initial E6 shard attempt claims resume evidence")
    else:
        if value.get("resumed_from_shard_sha256") != attempt_history[-1]["sha256"]:
            raise RuntimeError("E6 resumed-from hash differs from latest archived attempt")
        if "prior_recorded_case_hashes" not in value:
            raise RuntimeError("resumed E6 shard lacks prior successful-case evidence")

    status = value.get("status")
    allowed_statuses = {"complete"}
    if allow_running:
        allowed_statuses.add("running")
    if allow_retryable_failures:
        allowed_statuses.add("retryable_failed")
    if status not in allowed_statuses:
        if status == "retryable_failed":
            raise RuntimeError("E6 retryable-failed shard is not finalizable")
        raise RuntimeError("E6 shard is not complete and failure-free")
    completed_records = value.get("completed_cases")
    skipped_records = value.get("resume_skipped_cases")
    if not isinstance(completed_records, list) or not isinstance(skipped_records, list):
        raise RuntimeError("E6 shard case-evidence lists differ")
    by_case: dict[str, str] = {}
    case_record_origin: dict[str, str] = {}
    completed_ids: set[str] = set()
    skipped_ids: set[str] = set()
    for origin, records, target_ids in (
        ("completed", completed_records, completed_ids),
        ("resume_skipped", skipped_records, skipped_ids),
    ):
        for record in records:
            if not isinstance(record, Mapping) or set(record) != {"case_id", "sha256"}:
                raise RuntimeError("E6 shard case-evidence schema differs")
            case_id = str(record["case_id"])
            digest = _validate_sha256(record["sha256"], name=f"shard.{case_id}")
            if case_id in target_ids:
                raise RuntimeError("E6 shard has duplicate case evidence")
            if case_id not in planned_by_id:
                raise RuntimeError("E6 shard records an out-of-plan case")
            target_ids.add(case_id)
            by_case[case_id] = digest
            case_record_origin[case_id] = origin
    if completed_ids & skipped_ids:
        raise RuntimeError("E6 shard completed/resume case evidence overlaps")
    for case_id, digest in by_case.items():
        entry = planned_by_id[case_id]
        path = case_artifact_path(output_root, entry, shard_index=shard_index)
        if not path.is_file() or canonicalized_sha256_file(path) != digest:
            raise RuntimeError("E6 shard recorded case differs from physical evidence")
        case_completed_at = parse_utc_timestamp(
            _load_json(path).get("completed_at"), name=f"case.{case_id}.completed_at"
        )
        lower_bound = (
            attempt_started_at
            if case_record_origin[case_id] == "completed"
            else started_at
        )
        terminal_bound = completed_at or attempt_finished_at
        if case_completed_at < lower_bound or (
            terminal_bound is not None and case_completed_at > terminal_bound
        ):
            raise RuntimeError("E6 case timestamp falls outside its shard interval")
    prior = value.get("prior_recorded_case_hashes", {})
    if not isinstance(prior, Mapping):
        raise RuntimeError("E6 shard prior-recorded evidence differs")
    for case_id, digest_value in prior.items():
        if case_id not in planned_by_id:
            raise RuntimeError("E6 shard prior evidence is out of plan")
        digest = _validate_sha256(digest_value, name=f"shard.prior.{case_id}")
        path = case_artifact_path(output_root, planned_by_id[case_id], shard_index=shard_index)
        if not path.is_file() or canonicalized_sha256_file(path) != digest:
            raise RuntimeError("E6 shard prior evidence differs from physical case")
        case_completed_at = parse_utc_timestamp(
            _load_json(path).get("completed_at"), name=f"case.{case_id}.completed_at"
        )
        terminal_bound = completed_at or attempt_finished_at
        if case_completed_at < started_at or (
            terminal_bound is not None and case_completed_at > terminal_bound
        ):
            raise RuntimeError("E6 prior case timestamp falls outside shard interval")

    failure_history = value.get("failure_history")
    failures = value.get("failures")
    if not isinstance(failure_history, list) or not isinstance(failures, list):
        raise RuntimeError("E6 shard failure evidence lists differ")
    validated_failure_records: dict[tuple[str, int], dict[str, Any]] = {}
    bound_failure_paths: set[Path] = set()
    for record in failure_history:
        if not isinstance(record, Mapping) or set(record) != {
            "case_id",
            "attempt_index",
            "path",
            "sha256",
        }:
            raise RuntimeError("E6 shard failure-history schema differs")
        case_id = str(record["case_id"])
        failure_attempt = record["attempt_index"]
        if (
            case_id not in planned_by_id
            or isinstance(failure_attempt, bool)
            or not isinstance(failure_attempt, int)
            or not 0 <= failure_attempt <= attempt_index
        ):
            raise RuntimeError("E6 shard failure-history identity differs")
        identity = (case_id, failure_attempt)
        if identity in validated_failure_records:
            raise RuntimeError("E6 shard failure history has duplicate attempts")
        failure_path = (
            output_root
            / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
            / "failures"
            / case_id
            / f"attempt-{failure_attempt:03d}.json"
        )
        expected_record = {
            "case_id": case_id,
            "attempt_index": failure_attempt,
            "path": public_case_evidence_path(output_root, failure_path),
            "sha256": canonicalized_sha256_file(failure_path) if failure_path.is_file() else None,
        }
        if dict(record) != expected_record:
            raise RuntimeError("E6 shard failure-history path/hash differs")
        bound_failure_paths.add(failure_path.resolve())
        failure_payload = _load_json(failure_path)
        if set(failure_payload) != {
            "case_id",
            "attempt_index",
            "error_type",
            "sanitized_error_code",
            "contains_decoded_text",
            "contains_token_id_arrays",
            "failed_at",
        }:
            raise RuntimeError("E6 failure artifact schema differs")
        if (
            failure_payload["case_id"] != case_id
            or failure_payload["attempt_index"] != failure_attempt
            or not isinstance(failure_payload["error_type"], str)
            or not failure_payload["error_type"]
            or failure_payload["sanitized_error_code"] != "e6_case_execution_failed"
            or failure_payload["contains_decoded_text"] is not False
            or failure_payload["contains_token_id_arrays"] is not False
        ):
            raise RuntimeError("E6 failure artifact identity/privacy differs")
        failed_at = parse_utc_timestamp(
            failure_payload["failed_at"],
            name=f"failure.{case_id}.attempt{failure_attempt}.failed_at",
        )
        lower_bound = attempt_started_at if failure_attempt == attempt_index else started_at
        terminal_bound = completed_at or attempt_finished_at
        if failed_at < lower_bound or (
            terminal_bound is not None and failed_at > terminal_bound
        ):
            raise RuntimeError("E6 failure timestamp falls outside its attempt interval")
        validated_failure_records[identity] = dict(record)

    failure_root = (
        output_root
        / f"shard_{shard_index:03d}_of_{NUM_SHARDS:03d}"
        / "failures"
    )
    physical_failure_paths = (
        {path.resolve() for path in failure_root.glob("*/attempt-*.json")}
        if failure_root.exists()
        else set()
    )
    if physical_failure_paths != bound_failure_paths:
        raise RuntimeError("E6 physical failure files differ from immutable history")

    unresolved_cases: set[str] = set()
    for record in failures:
        if not isinstance(record, Mapping):
            raise RuntimeError("E6 unresolved failure record differs")
        case_id = str(record.get("case_id"))
        failure_attempt = record.get("attempt_index")
        if case_id in unresolved_cases:
            raise RuntimeError("E6 unresolved failures duplicate a case")
        if validated_failure_records.get((case_id, failure_attempt)) != dict(record):
            raise RuntimeError("E6 unresolved failure is not in immutable history")
        if failure_attempt != attempt_index:
            raise RuntimeError("E6 unresolved failure belongs to another attempt")
        unresolved_cases.add(case_id)

    if status == "running":
        if completed_at is not None or attempt_finished_at is not None:
            raise RuntimeError("running E6 shard must not have a terminal timestamp")
        if failures and not allow_retryable_failures:
            raise RuntimeError("running E6 shard reports retryable failures")
        return None
    if status == "retryable_failed":
        if not allow_retryable_failures:
            raise RuntimeError("E6 shard is retryable-failed, not finalizable")
        if not failures or attempt_finished_at is None or completed_at is not None:
            raise RuntimeError("retryable-failed E6 shard terminal evidence differs")
        return None
    if failures:
        raise RuntimeError("complete E6 shard retains unresolved failures")
    if attempt_finished_at is not None:
        raise RuntimeError("complete E6 shard has a retryable-attempt timestamp")
    if completed_at is None:
        raise RuntimeError("complete E6 shard lacks completed_at")
    if set(by_case) != set(planned):
        raise RuntimeError("E6 complete shard lacks exact planned case evidence")
    return by_case


def _archive_previous_shard_attempt(
    output_root: Path,
    shard_path: Path,
    previous: Mapping[str, Any],
) -> dict[str, Any]:
    attempt_index = int(previous["attempt_index"])
    shard_index = int(previous["shard_index"])
    archive_path = (
        output_root
        / "shards/history"
        / f"shard-{shard_index:03d}"
        / f"attempt-{attempt_index:03d}.json"
    )
    previous_bytes = shard_path.read_bytes()
    previous_sha256 = hashlib.sha256(previous_bytes).hexdigest()
    if not archive_path.exists():
        try:
            atomic_create_bytes(archive_path, previous_bytes)
        except FileExistsError:
            pass
    if canonicalized_sha256_file(archive_path) != previous_sha256:
        raise RuntimeError("E6 archived prior shard attempt differs from live evidence")
    return {
        "attempt_index": attempt_index,
        "status": previous["status"],
        "path": public_case_evidence_path(output_root, archive_path),
        "sha256": previous_sha256,
    }


def build_shard_attempt_state(
    *,
    output_root: Path,
    shard_path: Path,
    manifest: Mapping[str, Any],
    selected: Sequence[Mapping[str, Any]],
    shard_index: int,
    runtime: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
    attempt_started_at: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    attempt_start = parse_utc_timestamp(
        attempt_started_at, name="new_attempt.started_at"
    )
    prepared_at = parse_utc_timestamp(
        manifest.get("prepared_at"), name="manifest.prepared_at"
    )
    if attempt_start < prepared_at:
        raise RuntimeError("new E6 shard attempt predates preparation")
    planned_case_ids = [entry["case_id"] for entry in selected]
    prior_hashes: dict[str, str] = {}
    if previous is None:
        attempt_index = 0
        started_at = attempt_started_at
        attempt_history: list[dict[str, Any]] = []
        failure_history: list[dict[str, Any]] = []
    else:
        if previous.get("status") == "complete":
            raise RuntimeError("complete E6 shard must not start another attempt")
        _validate_shard_manifest(
            previous,
            manifest,
            output_root,
            shard_index=shard_index,
            allow_running=True,
            allow_retryable_failures=True,
        )
        previous_lower_bound_name = (
            "attempt_finished_at"
            if previous.get("status") == "retryable_failed"
            else "attempt_started_at"
        )
        previous_lower_bound = parse_utc_timestamp(
            previous.get(previous_lower_bound_name),
            name=f"previous_shard.{previous_lower_bound_name}",
        )
        if attempt_start < previous_lower_bound:
            raise RuntimeError("new E6 resume attempt predates the previous attempt")
        archive_record = _archive_previous_shard_attempt(
            output_root, shard_path, previous
        )
        attempt_index = int(previous["attempt_index"]) + 1
        started_at = str(previous["started_at"])
        attempt_history = [
            dict(record) for record in previous["attempt_history"]
        ] + [archive_record]
        failure_history = [
            dict(record) for record in previous["failure_history"]
        ]
        for field in ("completed_cases", "resume_skipped_cases"):
            for record in previous[field]:
                case_id = str(record["case_id"])
                digest = str(record["sha256"])
                if case_id in prior_hashes and prior_hashes[case_id] != digest:
                    raise RuntimeError("E6 resume records conflicting successful hashes")
                prior_hashes[case_id] = digest
    state: dict[str, Any] = {
        "schema_version": SHARD_SCHEMA_VERSION,
        "status": "running",
        "run_fingerprint": manifest["run_fingerprint"],
        "shard_index": shard_index,
        "num_shards": NUM_SHARDS,
        "planned_case_ids": planned_case_ids,
        "completed_cases": [],
        "resume_skipped_cases": [],
        "failures": [],
        "failure_history": failure_history,
        "attempt_index": attempt_index,
        "attempt_history": attempt_history,
        "runtime": dict(runtime),
        "started_at": started_at,
        "attempt_started_at": attempt_started_at,
    }
    if previous is not None:
        state["resumed_from_shard_sha256"] = archive_record["sha256"]
        state["prior_recorded_case_hashes"] = prior_hashes
    return state, prior_hashes


def public_case_evidence_path(output_root: Path, case_path: Path) -> str:
    try:
        return case_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return case_path.relative_to(output_root).as_posix()


def validate_case_evidence_record(
    record: Any,
    *,
    output_root: Path,
    case_path: Path,
    entry: Mapping[str, Any],
    shard_digest: str,
) -> None:
    if not isinstance(record, Mapping) or set(record) != {"case_id", "path", "sha256"}:
        raise RuntimeError("E6 completion case-evidence record differs")
    expected = {
        "case_id": entry["case_id"],
        "path": public_case_evidence_path(output_root, case_path),
        "sha256": canonicalized_sha256_file(case_path),
    }
    if dict(record) != expected:
        raise RuntimeError("E6 completion case identity/path/hash differs")
    if expected["sha256"] != shard_digest:
        raise RuntimeError("E6 case/completion hash differs from independent shard evidence")


def finalize_if_complete(
    output_root: Path, manifest: Mapping[str, Any], *, require_complete: bool
) -> dict[str, Any] | None:
    shard_case_hashes: dict[int, dict[str, str]] = {}
    shard_completed_at: dict[int, datetime] = {}
    for shard_index in range(NUM_SHARDS):
        shard_path = output_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
        if not shard_path.is_file():
            if require_complete:
                raise RuntimeError(f"missing E6 shard manifest: {shard_index}")
            return None
        shard_payload = _load_json(shard_path)
        ready = _validate_shard_manifest(
            shard_payload,
            manifest,
            output_root,
            shard_index=shard_index,
            allow_running=not require_complete,
        )
        if ready is None:
            return None
        shard_case_hashes[shard_index] = ready
        shard_completed_at[shard_index] = parse_utc_timestamp(
            shard_payload["completed_at"], name=f"shard.{shard_index}.completed_at"
        )

    cases: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    for entry in manifest["plan"]:
        shard_index = int(entry["global_index"]) % NUM_SHARDS
        path = case_artifact_path(output_root, entry, shard_index=shard_index)
        if not path.is_file():
            raise RuntimeError(f"missing E6 case: {entry['case_id']}")
        digest = canonicalized_sha256_file(path)
        if shard_case_hashes[shard_index].get(str(entry["case_id"])) != digest:
            raise RuntimeError("E6 case hash differs from completed shard evidence")
        payload = _load_json(path)
        validate_existing_case(
            payload,
            entry,
            run_fingerprint=str(manifest["run_fingerprint"]),
            shard_index=shard_index,
        )
        cases.append(payload)
        evidence.append(
            {
                "case_id": entry["case_id"],
                "path": public_case_evidence_path(output_root, path),
                "sha256": digest,
            }
        )
    completion = {
        "schema_version": COMPLETION_SCHEMA_VERSION,
        "status": "complete",
        "run_fingerprint": manifest["run_fingerprint"],
        "complete_cases": len(cases),
        "paths_per_case": len(PATH_IDS),
        "greedy_cases": sum(bool(case["run_greedy_64"]) for case in cases),
        "all_e5_anchors_reproduced": all(
            len(case["e5_anchor_reproduction"]) == len(E5_ANCHORS) for case in cases
        ),
        "full_gold_hybrid_all_equal_pf_split": all(
            bool(case["full_gold_hybrid_equals_pf_split"]) for case in cases
        ),
        "case_evidence": evidence,
        "contains_decoded_text": False,
        "contains_token_id_arrays": False,
        "completed_at": utc_now(),
    }
    if len(cases) != EXPECTED_CASES or completion["greedy_cases"] != 30:
        raise RuntimeError("E6 completion counts differ from protocol")
    path = output_root / "completion.json"
    if not path.exists():
        try:
            atomic_create_json(path, completion)
        except FileExistsError:
            pass
    existing = _load_json(path)
    left = {key: value for key, value in existing.items() if key != "completed_at"}
    right = {key: value for key, value in completion.items() if key != "completed_at"}
    if left != right:
        raise RuntimeError("existing E6 completion differs from current evidence")
    completion_at = parse_utc_timestamp(
        existing.get("completed_at"), name="completion.completed_at"
    )
    if completion_at < max(shard_completed_at.values()):
        raise RuntimeError("E6 completion predates a completed shard")
    assert_public_payload(existing)
    return existing


def complete_shard_noop_if_present(
    output_root: Path,
    manifest: Mapping[str, Any],
    *,
    shard_index: int,
    resume: bool,
) -> dict[str, Any] | None:
    shard_path = output_root / "shards" / f"shard-{shard_index:03d}-of-002.json"
    if not shard_path.is_file():
        return None
    previous = _load_json(shard_path)
    if previous.get("status") != "complete":
        return None
    if not resume:
        raise FileExistsError(f"E6 shard already complete: {shard_path}")
    before = canonicalized_sha256_file(shard_path)
    _validate_shard_manifest(
        previous,
        manifest,
        output_root,
        shard_index=shard_index,
        allow_running=False,
    )
    finalize_if_complete(output_root, manifest, require_complete=False)
    if canonicalized_sha256_file(shard_path) != before:
        raise RuntimeError("complete E6 shard changed during idempotent no-op")
    return {
        "action": "already_complete_noop",
        "shard": shard_index,
        "shard_sha256": before,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/models/smollm2-1.7b-base.yaml")
    )
    parser.add_argument(
        "--model-root", type=Path, default=Path("artifacts/models/smollm2-1.7b-base")
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("artifacts/datasets/wikitext")
    )
    parser.add_argument(
        "--sample-manifest",
        type=Path,
        default=Path("results/e4/wikitext2_replay_sample_manifest.json"),
    )
    parser.add_argument(
        "--dataset-log",
        type=Path,
        default=Path("results/environment/remote/e4_wikitext_dataset_manifest.json"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/raw/remote/e6/factorial_anatomy_v1"),
    )
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--physical-gpu-index", type=int, choices=(0, 1))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    for field in (
        "config",
        "model_root",
        "dataset_root",
        "sample_manifest",
        "dataset_log",
        "output_root",
    ):
        setattr(args, field, resolve_project_path(getattr(args, field)))
    if args.prepare_only and args.finalize_only:
        raise ValueError("--prepare-only and --finalize-only are mutually exclusive")
    if args.num_shards != NUM_SHARDS:
        raise ValueError("reportable E6 requires exactly two shards")

    sample_manifest = load_verified_sample_manifest(args.sample_manifest)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("E6 model revision differs from protocol")
    if config.get("torch_dtype") != "bfloat16" or config.get(
        "attention_implementation"
    ) != "eager":
        raise RuntimeError("E6 is frozen to BF16 eager attention")
    provenance = provenance_hashes(args.config, args.dataset_log)
    plan = primary_case_plan(sample_manifest)
    fingerprint_payload = build_fingerprint_payload(plan, provenance)

    if args.prepare_only:
        manifest, path = ensure_prepared_manifest(args.output_root, fingerprint_payload)
        print(
            json.dumps(
                {
                    "action": "prepared",
                    "path": str(path),
                    "planned_cases": len(plan),
                    "paths_per_case": len(PATH_IDS),
                    "run_fingerprint": manifest["run_fingerprint"],
                }
            )
        )
        return

    manifest, manifest_path = require_prepared_manifest(
        args.output_root, fingerprint_payload
    )
    if args.finalize_only:
        completion = finalize_if_complete(args.output_root, manifest, require_complete=True)
        print(
            json.dumps(
                {
                    "action": "finalized",
                    "complete_cases": completion["complete_cases"],
                    "completion": str(args.output_root / "completion.json"),
                }
            )
        )
        return

    if args.shard_index is not None:
        no_op = complete_shard_noop_if_present(
            args.output_root,
            manifest,
            shard_index=args.shard_index,
            resume=bool(args.resume),
        )
        if no_op is not None:
            print(json.dumps(no_op))
            return

    runtime = _runtime_imports()
    torch = runtime["torch"]
    transformers = runtime["transformers"]
    e1 = runtime["e1"]
    e4 = runtime["e4"]
    if transformers.__version__ != EXPECTED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"E6 requires transformers {EXPECTED_TRANSFORMERS_VERSION}, got {transformers.__version__}"
        )
    if torch.__version__ != EXPECTED_TORCH_VERSION:
        raise RuntimeError(
            f"E6 requires torch {EXPECTED_TORCH_VERSION}, got {torch.__version__}"
        )
    if torch.version.cuda != EXPECTED_CUDA_RUNTIME:
        raise RuntimeError(
            f"E6 requires CUDA runtime {EXPECTED_CUDA_RUNTIME}, got {torch.version.cuda}"
        )
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != EXPECTED_CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            "E6 requires CUBLAS_WORKSPACE_CONFIG=:4096:8 from the frozen runtime contract"
        )
    if args.shard_index is None or args.physical_gpu_index is None:
        raise ValueError("GPU execution requires shard and physical GPU indices")
    if args.physical_gpu_index != args.shard_index:
        raise RuntimeError("frozen E6 maps shard 0/1 to physical GPU 0/1 respectively")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.physical_gpu_index):
        raise RuntimeError("run E6 through the GPU guard with the declared physical GPU")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU guard must expose exactly one CUDA device")
    guard_preflight = e4.latest_guard_preflight(args.physical_gpu_index)
    e4.verify_dataset_log(args.dataset_log)

    model_path = args.model_root / MODEL_REVISION
    e4.verify_tokenizer_files(model_path, sample_manifest)
    e4.verify_model_files(
        model_path,
        PROJECT_ROOT / "results/environment/remote/model_manifest_smollm2_1.7b.json",
    )
    tokenizer = runtime["AutoTokenizer"].from_pretrained(model_path, local_files_only=True)
    token_stream = e4.rebuild_token_stream(args.dataset_root, tokenizer, sample_manifest)
    e4.verify_all_manifest_token_hashes(token_stream, sample_manifest)

    torch.manual_seed(20_260_726 + args.shard_index)
    torch.cuda.set_device(torch.device("cuda:0"))
    torch.cuda.manual_seed_all(20_260_726 + args.shard_index)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = (
        runtime["AutoModelForCausalLM"].from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .to(torch.device("cuda:0"))
        .eval()
    )
    head_dim = int(model.config.hidden_size) // int(model.config.num_attention_heads)
    architecture = (
        int(model.config.num_hidden_layers),
        int(model.config.num_key_value_heads),
        head_dim,
    )
    if architecture != (EXPECTED_LAYERS, EXPECTED_KV_HEADS, EXPECTED_HEAD_DIM):
        raise RuntimeError(f"E6 architecture differs: {architecture}")
    if (
        runtime["rotary_family"](model) != "llama"
        or int(model.config.max_position_embeddings) != 8192
        or str(model.config._attn_implementation) != "eager"
    ):
        raise RuntimeError("E6 loaded model position/attention configuration differs")
    logit_name, logit_kwargs = e1._last_logit_kwarg(model)  # pylint: disable=protected-access

    selected = shard_plan(plan, shard_index=args.shard_index, num_shards=args.num_shards)
    shard_path = args.output_root / "shards" / f"shard-{args.shard_index:03d}-of-002.json"
    runtime_evidence = {
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "visible_gpu": torch.cuda.get_device_name(torch.device("cuda:0")),
        "physical_gpu_index": args.physical_gpu_index,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "last_logit_forward_kwarg": logit_name,
        "manifest_sha256": canonicalized_sha256_file(manifest_path),
        "gpu_guard_preflight": {
            "path": guard_preflight["path"],
            "sha256": guard_preflight["sha256"],
        },
    }
    previous: dict[str, Any] | None = None
    if shard_path.exists():
        previous = _load_json(shard_path)
        if not args.resume:
            raise FileExistsError(f"E6 shard already exists: {shard_path}")
    state, prior_hashes = build_shard_attempt_state(
        output_root=args.output_root,
        shard_path=shard_path,
        manifest=manifest,
        selected=selected,
        shard_index=args.shard_index,
        runtime=runtime_evidence,
        previous=previous,
        attempt_started_at=utc_now(),
    )
    atomic_replace_json(shard_path, state)

    with torch.inference_mode():
        for entry in selected:
            case_path = case_artifact_path(
                args.output_root, entry, shard_index=args.shard_index
            )
            recorded = prior_hashes.get(str(entry["case_id"]))
            if case_path.exists():
                if not args.resume:
                    raise FileExistsError(f"E6 case already exists: {case_path}")
                digest = canonicalized_sha256_file(case_path)
                validate_existing_case(
                    _load_json(case_path),
                    entry,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                )
                if recorded is not None and recorded != digest:
                    raise RuntimeError("E6 resumed case hash differs from shard evidence")
                state["resume_skipped_cases"].append(
                    {"case_id": entry["case_id"], "sha256": digest}
                )
                atomic_replace_json(shard_path, state)
                continue
            if recorded is not None:
                raise RuntimeError("E6 recorded case disappeared before resume")
            try:
                payload = run_one_case(
                    runtime,
                    model,
                    sample_manifest,
                    token_stream,
                    entry,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                    logit_kwargs=logit_kwargs,
                )
                validate_existing_case(
                    payload,
                    entry,
                    run_fingerprint=str(manifest["run_fingerprint"]),
                    shard_index=args.shard_index,
                )
                atomic_create_json(case_path, payload)
                state["completed_cases"].append(
                    {"case_id": entry["case_id"], "sha256": canonicalized_sha256_file(case_path)}
                )
                print(json.dumps({"action": "complete", "case_id": entry["case_id"]}))
            except Exception as error:  # preserve the exact remaining plan
                failure = {
                    "case_id": entry["case_id"],
                    "attempt_index": state["attempt_index"],
                    "error_type": type(error).__name__,
                    "sanitized_error_code": "e6_case_execution_failed",
                    "contains_decoded_text": False,
                    "contains_token_id_arrays": False,
                    "failed_at": utc_now(),
                }
                failure_path = (
                    case_path.parent.parent
                    / "failures"
                    / str(entry["case_id"])
                    / f"attempt-{state['attempt_index']:03d}.json"
                )
                atomic_create_json(failure_path, failure)
                failure_record = {
                    "case_id": entry["case_id"],
                    "attempt_index": state["attempt_index"],
                    "path": public_case_evidence_path(args.output_root, failure_path),
                    "sha256": canonicalized_sha256_file(failure_path),
                }
                state["failures"].append(failure_record)
                state["failure_history"].append(failure_record)
                print(
                    json.dumps(
                        {
                            "action": "failure",
                            "case_id": entry["case_id"],
                            "error_type": type(error).__name__,
                        }
                    ),
                    file=sys.stderr,
                )
            finally:
                atomic_replace_json(shard_path, state)

    if state["failures"]:
        state["status"] = "retryable_failed"
        state["attempt_finished_at"] = utc_now()
    else:
        state["status"] = "complete"
        state["completed_at"] = utc_now()
    atomic_replace_json(shard_path, state)
    if state["failures"]:
        raise RuntimeError(f"E6 shard completed with {len(state['failures'])} failures")
    finalize_if_complete(args.output_root, manifest, require_complete=False)


if __name__ == "__main__":
    main()
