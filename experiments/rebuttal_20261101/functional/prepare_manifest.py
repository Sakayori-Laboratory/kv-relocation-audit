#!/usr/bin/env python3
"""Freeze the token geometry of the functional audit; loads only the tokenizer, never the model."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from prepare_data import canonical, digest, validate_generator_record, write_new

ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = Path(__file__).resolve().parent
MODEL_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
SYSTEM = "You are a careful Python programmer. Repair the provided function and preserve its interface."
BEFORE = "Fix the bug in the following Python code according to its documentation. Return only the complete corrected Python code in a single fenced Python block.\n\n```python\n"
AFTER = "\n```\n\nThe response begins with an unchanged code prefix. Continue that prefix from the current position; do not repeat it."
PATHS = ["pf_one_chunk", "pf_split", "tx_b1", "suffix50", "pf_suffix50"]
CPU_BACKEND = "disposable-cpu-pod-chroot-seccomp-v1"
HEX64 = re.compile(r"[0-9a-f]{64}")

def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def validate_cpu_controls(control, safety, phase, preparation_sha, selected_ids):
    """Require complete controls from the same current executor, without running it."""
    expected = 20 if phase == "engineering" else 164
    if (len(selected_ids) != expected or len(set(selected_ids)) != expected
            or control.get("schema") != "functional-reference-controls-v1"
            or control.get("phase") != phase or control.get("tasks") != expected
            or control.get("passed") != expected or control.get("all_passed") is not True
            or control.get("failed_task_ids") != []
            or control.get("preparation_receipt_sha256") != preparation_sha
            or safety.get("all_passed") is not True):
        raise ValueError("complete reference and safety controls are required")
    environment = control.get("sandbox")
    if not environment or environment != safety.get("sandbox"):
        raise ValueError("reference and safety controls used different sandbox identities")
    if environment.get("backend") == CPU_BACKEND:
        if (safety.get("schema") != "functional-cpu-pod-safety-controls-v1"
                or not HEX64.fullmatch(environment.get("runtime_fingerprint", ""))
                or not environment.get("pod_id") or not environment.get("python")
                or environment.get("worker_sha256") != file_hash(DIRECTORY/"cpu_pod_worker.py")
                or environment.get("backend_sha256") != file_hash(DIRECTORY/"cpu_pod_sandbox.py")):
            raise ValueError("CPU sandbox controls do not bind the current executor")
        expected_sources = {name: file_hash(DIRECTORY/name) for name in
                            ("cpu_pod_worker.py", "cpu_pod_sandbox.py", "check_cpu_pod_safety.py")}
        if safety.get("source_hashes") != expected_sources:
            raise ValueError("CPU safety fixture or executor changed after controls")
    elif "backend" not in environment and "image_id" in environment:
        if (safety.get("schema") != "functional-safety-controls-v1"
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", environment["image_id"])
                or environment.get("sandbox_entry_sha256") != file_hash(DIRECTORY/"sandbox_entry.py")):
            raise ValueError("Docker controls do not bind the current executor")
    else:
        raise ValueError("unknown sandbox backend")
    fixtures = safety.get("controls", [])
    required = {"pass": "pass", "failure": "fail", "exception": "fail",
                "timeout": "timeout", "isolation": "pass"}
    if len(fixtures) != len(required) or {r.get("name") for r in fixtures} != set(required):
        raise ValueError("incomplete safety control family")
    for row in fixtures:
        if (row.get("control_passed") is not True
                or row.get("expected") != required[row["name"]]
                or row.get("result", {}).get("status") != required[row["name"]]):
            raise ValueError("a required safety control failed")


def validate_reference_receipts(summary_path, control, selected_ids):
    receipts = control.get("cases", [])
    expected = {task_id.replace("/", "__")+".json": task_id for task_id in selected_ids}
    if len(receipts) != len(expected) or {r.get("path") for r in receipts} != set(expected):
        raise ValueError("reference receipts must cover every selected task exactly once")
    for receipt in receipts:
        path = summary_path.parent/receipt["path"]
        if file_hash(path) != receipt["sha256"]:
            raise ValueError("reference control receipt hash mismatch")
        row = json.loads(path.read_text())
        if (row.get("task_id") != expected[receipt["path"]]
                or receipt.get("task_id") != row.get("task_id")
                or row.get("control_passed") is not True
                or row.get("reference", {}).get("passed") is not True
                or row.get("buggy", {}).get("passed") is not False
                or row["reference"].get("test_spec_sha256") != row["buggy"].get("test_spec_sha256")
                or not HEX64.fullmatch(row["reference"].get("test_spec_sha256", ""))):
            raise ValueError("reference correctness receipt is incomplete or failed")


def validate_pilot(summary_path, manifest_path, current, expected_engineering_ids):
    """A passing pilot must be the completed engineering phase of this exact setup."""
    pilot = json.loads(summary_path.read_text())
    original = json.loads(manifest_path.read_text())
    identity = dict(original)
    fingerprint = identity.pop("fingerprint")
    if digest(canonical(identity)) != fingerprint:
        raise ValueError("engineering manifest fingerprint mismatch")
    if (pilot.get("schema") != "functional-outcome-summary-v1"
            or pilot.get("phase") != "engineering" or pilot.get("tasks") != 20
            or pilot.get("decision") != "ALLOW_FORMAL_FREEZE"
            or pilot.get("fingerprint") != fingerprint
            or pilot.get("manifest_sha256") != file_hash(manifest_path)
            or original.get("phase") != "engineering"
            or original.get("protocol_id") != "rebuttal-r3-functional-engineering-v1"
            or pilot.get("sandbox") != current["sandbox"]):
        raise ValueError("engineering summary does not identify a complete matching pilot")
    for field in ("model_id", "model_revision", "model_files", "source_hashes", "sandbox", "execution"):
        if original.get(field) != current[field]:
            raise ValueError("engineering setup changed: "+field)
    for field in ("preparation_receipt_sha256", "generation_inputs_sha256"):
        if original["external_evidence"].get(field) != current["external_evidence"][field]:
            raise ValueError("engineering task preparation changed: "+field)
    task_ids = [r["task_id"] for r in original["cases"]]
    if len(task_ids) != 20 or set(task_ids) != set(expected_engineering_ids):
        raise ValueError("engineering task population mismatch")
    if (len(original.get("controls", [])) != 2
            or not {r["task_id"] for r in original["controls"]}.issubset(task_ids)):
        raise ValueError("engineering endpoint controls are incomplete")
    expected = {"cases/"+hashlib.sha256(task_id.encode()).hexdigest()[:20]+".json": task_id
                for task_id in task_ids}
    receipts = pilot.get("cases", [])
    if len(receipts) != 20 or {r.get("path") for r in receipts} != set(expected):
        raise ValueError("engineering summary does not cover all 20 task receipts")
    counts = {path: 0 for path in PATHS}
    for receipt in receipts:
        source = summary_path.parent/receipt["path"]
        if file_hash(source) != receipt["sha256"]:
            raise ValueError("engineering functional receipt hash mismatch")
        row = json.loads(source.read_text())
        if (row.get("task_id") != expected[receipt["path"]]
                or row.get("fingerprint") != fingerprint
                or set(row.get("paths", {})) != set(PATHS)
                or not HEX64.fullmatch(row.get("generation_sha256", ""))):
            raise ValueError("engineering task evidence is incomplete or foreign")
        for path in PATHS:
            value = row["paths"][path]
            if type(value.get("passed")) is not bool or value.get("status") not in ("pass", "fail", "timeout", "truncated"):
                raise ValueError("missing engineering path verdict")
            counts[path] += int(value["passed"])
    if (counts != pilot.get("passed_by_path") or counts["pf_one_chunk"] < 5
            or counts["pf_one_chunk"] != pilot.get("pf_one_chunk_passed")):
        raise ValueError("engineering PF admission threshold not supported by case evidence")

def geometry(record, tokenizer):
    validate_generator_record(record)
    sentinel = "<KV_FUNCTIONAL_SOURCE_20261101>"
    if sentinel in record["source_code"]:
        raise ValueError("reserved marker in source")
    template = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": BEFORE + sentinel + AFTER}],
        tokenize=False, add_generation_prompt=True)
    if template.count(sentinel) != 1:
        raise ValueError("source marker not unique")
    before, after = template.split(sentinel)
    before_ids = tokenizer.encode(before, add_special_tokens=False)
    after_ids = tokenizer.encode(after + "```python\n", add_special_tokens=False)
    encoded = tokenizer(record["source_code"], add_special_tokens=False, return_offsets_mapping=True)
    old = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    boundary = record["oracle_common_prefix_chars"]
    common = 0
    for start, end in offsets:
        if end <= boundary and end > start:
            common += 1
        else:
            break
    if common < 2:
        raise ValueError("fewer_than_two_complete_common_tokens")
    prefix = old[:common]
    prefix_text = tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
    if not record["source_code"].startswith(prefix_text):
        raise ValueError("decoded_prefix_not_verbatim")
    if len(prefix_text) > boundary:
        raise ValueError("token_crosses_oracle_boundary")
    length = min(512, common)
    span = prefix[-length:]
    target = before_ids + old + after_ids + prefix[:-length]
    source_start = len(before_ids) + common - length
    if target[source_start:source_start+length] != span:
        raise ValueError("source_and_target_span_tokens_differ")
    decoded = tokenizer.decode(target, clean_up_tokenization_spaces=False)
    expected = before + record["source_code"] + after + "```python\n" + tokenizer.decode(prefix[:-length], clean_up_tokenization_spaces=False)
    if decoded != expected:
        raise ValueError("segmented_chat_decode_mismatch")
    if len(target) + length + 512 > 8192:
        raise ValueError("frozen_8192_token_context_budget_exceeded")
    return {"task_id": record["task_id"], "dataset": record["dataset"],
            "source_sha256": record["source_sha256"], "source_start": source_start,
            "prefix_ids": target, "span_ids": span, "output_prefix_ids": prefix,
            "expected_decoded_prefix": prefix_text,
            "oracle_common_prefix_chars": boundary, "common_token_count": common,
            "N": len(target), "L": length,
            "token_sha256": {"prefix_ids": digest(canonical(target)),
                             "span_ids": digest(canonical(span)),
                             "output_prefix_ids": digest(canonical(prefix))}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--reference-controls", type=Path, required=True)
    parser.add_argument("--safety-controls", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--phase", choices=["engineering", "formal"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--pilot-summary", type=Path)
    parser.add_argument("--pilot-manifest", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("refuse to replace frozen manifest")
    receipt = json.loads((args.prepared / "preparation_receipt.json").read_text())
    inputs = args.prepared / "generation_inputs.jsonl"
    if file_hash(inputs) != receipt["generation_inputs_sha256"]:
        raise ValueError("generation input hash mismatch")
    control = json.loads(args.reference_controls.read_text())
    safety = json.loads(args.safety_controls.read_text())
    role = "engineering_selected" if args.phase == "engineering" else "formal_candidate"
    records = [json.loads(line) for line in inputs.read_text().splitlines() if line.strip()]
    selected = [r for r in records if r["split_role"] == role]
    selected_ids = [r["task_id"] for r in selected]
    validate_cpu_controls(control, safety, args.phase,
                          file_hash(args.prepared/"preparation_receipt.json"), selected_ids)
    validate_reference_receipts(args.reference_controls, control, selected_ids)
    if args.phase == "formal" and (not args.pilot_summary or not args.pilot_manifest):
        raise ValueError("formal freeze requires both engineering summary and manifest")
    if args.phase == "engineering" and (args.pilot_summary or args.pilot_manifest):
        raise ValueError("engineering freeze cannot inherit another pilot")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    cases = [geometry(r, tokenizer) for r in selected]
    if len(cases) != (20 if args.phase == "engineering" else 164):
        raise ValueError("unexpected complete phase size; do not silently filter cases")
    by_length = sorted(cases, key=lambda r: (r["L"], r["task_id"]))
    controls = [by_length[0], by_length[-1]]
    generation = json.loads((args.model_path / "generation_config.json").read_text())
    eos = generation["eos_token_id"]
    source_files = sorted(DIRECTORY.glob("*.py")) + [DIRECTORY / "PROTOCOL.md", DIRECTORY / "Dockerfile", DIRECTORY / "run_functional_phase.sh"]
    source_files += [ROOT / name for name in [
        "experiments/e1_oracle_benchmark.py", "experiments/e4_wikitext_replay.py",
        "experiments/e2_transplant_quality.py", "src/direct_kv/hf_qwen.py", "src/direct_kv/hf_rope.py",
        "experiments/rebuttal_20261101/gpu_quality_guard.py"]]
    required = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json"]
    model_files = {name: file_hash(args.model_path/name) for name in required}
    index = json.loads((args.model_path / "model.safetensors.index.json").read_text())
    model_files.update({name: file_hash(args.model_path/name) for name in sorted(set(index["weight_map"].values()))})
    manifest = {"protocol_id": "rebuttal-r3-functional-" + args.phase + "-v1",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "phase": args.phase,
                "base_commit": args.base_commit, "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "model_revision": MODEL_REVISION, "model_files": model_files,
                "source_hashes": {str(p.relative_to(ROOT)): file_hash(p) for p in source_files},
                "external_evidence": {"preparation_receipt_sha256": file_hash(args.prepared / "preparation_receipt.json"),
                                      "generation_inputs_sha256": file_hash(inputs),
                                      "reference_controls_sha256": file_hash(args.reference_controls),
                                      "safety_controls_sha256": file_hash(args.safety_controls)},
                "sandbox": control["sandbox"], "execution": {
                    "paths": PATHS, "dtype": "bfloat16", "attention": "eager", "batch_size": 1,
                    "max_new_tokens": 512, "eos_token_ids": eos if isinstance(eos, list) else [eos],
                    "close_fence": "```", "timing_claims": False, "physical_gpu": 1,
                    "closing_fence_rule": "independent_line_0_to_3_spaces_exact_three_backticks_optional_trailing_space_v1",
                    "seed": 20261101, "transformers_version": "5.14.1", "tf32": False,
                    "prefix_assistance": "oracle unchanged prefix, no future gold tokens"},
                "controls": controls, "cases": cases,
                "engineering_gate": {"pf_minimum_passed": 5, "denominator": 20,
                                     "selection_uses_candidate_outcomes": False},
                "statistics": {"unit": "task", "bootstrap_seed": 20261101, "bootstrap_replicates": 10000,
                               "primary": "paired function pass difference: tx_b1 - pf_one_chunk",
                               "secondary": "paired function pass difference: suffix50 - pf_one_chunk",
                               "quality_gate_inherited_from_token_fidelity": False}}
    if args.phase == "formal":
        engineering_ids = [r["task_id"] for r in records if r["split_role"] == "engineering_selected"]
        validate_pilot(args.pilot_summary, args.pilot_manifest, manifest, engineering_ids)
        manifest["external_evidence"]["pilot_summary_sha256"] = file_hash(args.pilot_summary)
        manifest["external_evidence"]["pilot_manifest_sha256"] = file_hash(args.pilot_manifest)
    manifest["fingerprint"] = digest(canonical(manifest))
    write_new(args.output, canonical(manifest)+b"\n", private=True)
    print(json.dumps({"manifest": str(args.output), "fingerprint": manifest["fingerprint"],
                      "cases": len(cases), "N": [min(c["N"] for c in cases), max(c["N"] for c in cases)],
                      "L": [min(c["L"] for c in cases), max(c["L"] for c in cases)], "model_forward": False}))

if __name__ == "__main__":
    main()
