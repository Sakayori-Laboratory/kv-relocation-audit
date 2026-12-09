#!/usr/bin/env python3
"""Check the correct and the buggy reference implementations in the isolated sandbox; loads and runs no language model."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

from prepare_data import canonical, write_new


def select_backend(*, image_id=None, runtime_root=None):
    """Require one explicit backend; selection never launches or falls back."""
    if (image_id is None) == (runtime_root is None):
        raise ValueError("choose exactly one of --image-id or --runtime-root")
    if runtime_root is not None:
        return importlib.import_module("cpu_pod_sandbox"), Path(runtime_root)
    return importlib.import_module("sandbox"), image_id


def add_backend_arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image-id", help="explicitly approved immutable Docker image ID; Docker is never started automatically")
    group.add_argument("--runtime-root", type=Path, help="frozen isolated runtime inside the approved disposable CPU pod")


def rows(path: Path) -> dict:
    values = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    result = {r["task_id"]: r for r in values}
    if len(result) != len(values):
        raise RuntimeError("duplicate task IDs")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_backend_arguments(parser)
    parser.add_argument("--phase", choices=["engineering", "formal"], default="engineering")
    parser.add_argument("--timeout", type=float, default=15)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refuse to overwrite existing control results")
    prepared = args.prepared.resolve()
    receipt = json.loads((prepared / "preparation_receipt.json").read_text())
    for name, key in [("generation_inputs.jsonl", "generation_inputs_sha256"),
                      ("evaluation_private.jsonl", "evaluation_private_sha256")]:
        if hashlib.sha256((prepared / name).read_bytes()).hexdigest() != receipt[key]:
            raise RuntimeError("prepared input digest mismatch")
    public = rows(prepared / "generation_inputs.jsonl")
    private = rows(prepared / "evaluation_private.jsonl")
    if set(public) != set(private):
        raise RuntimeError("generator/private task mismatch")
    role = "engineering_selected" if args.phase == "engineering" else "formal_candidate"
    selected = [r for r in public.values() if r["split_role"] == role]
    expected_count = 20 if args.phase == "engineering" else 164
    if len(selected) != expected_count:
        raise RuntimeError("reference controls require the complete frozen phase")
    backend, backend_target = select_backend(image_id=args.image_id, runtime_root=args.runtime_root)
    environment = backend.preflight(backend_target)  # Stop if unavailable; never switch backends.
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for candidate in selected:
        task_id = candidate["task_id"]
        secret = private[task_id]
        if hashlib.sha256(canonical(secret["test_spec"])).hexdigest() != secret["test_spec_sha256"]:
            raise RuntimeError("reference test specification checksum mismatch")
        gold = backend.evaluate(secret["reference_code"], secret, backend_target,
                                test_timeout=args.timeout, require_preflight=False)
        buggy = backend.evaluate(candidate["source_code"], secret, backend_target,
                                 test_timeout=args.timeout, require_preflight=False)
        # Every case reuses the full stable identity that passed this run's preflight; the lightweight per-case call does not replace that binding.
        gold["sandbox"], buggy["sandbox"] = environment, environment
        record = {"task_id": task_id, "reference": gold, "buggy": buggy,
                  "control_passed": gold["passed"] and not buggy["passed"],
                  "model_forward_performed": False}
        records.append(record)
        write_new(args.output / (task_id.replace("/", "__") + ".json"), canonical(record) + b"\n")
        print(json.dumps({"task_id": task_id, "control_passed": record["control_passed"],
                          "reference": gold["status"], "buggy": buggy["status"]}), flush=True)
    summary = {
        "schema": "functional-reference-controls-v1", "phase": args.phase,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "sandbox": environment,
        "preparation_receipt_sha256": hashlib.sha256((prepared / "preparation_receipt.json").read_bytes()).hexdigest(),
        "tasks": len(records), "passed": sum(r["control_passed"] for r in records),
        "all_passed": all(r["control_passed"] for r in records),
        "failed_task_ids": [r["task_id"] for r in records if not r["control_passed"]],
        "test_spec_sha256": {r["task_id"]: private[r["task_id"]]["test_spec_sha256"] for r in records},
        "test_code_sha256": {r["task_id"]: hashlib.sha256(private[r["task_id"]]["test_spec"]["test_code"].encode()).hexdigest()
                             for r in records},
        "cases": [{"task_id": r["task_id"], "path": r["task_id"].replace("/", "__")+".json",
                   "sha256": hashlib.sha256((args.output/(r["task_id"].replace("/", "__")+".json")).read_bytes()).hexdigest()}
                  for r in records],
        "model_forward_performed": False,
        "selection_changed_by_controls": False,
        "decision": "READY_FOR_TOKENIZER_AND_PROTOCOL_CHECK" if all(r["control_passed"] for r in records) else "STOP_REVIEW_REFERENCE_TEST_COMPATIBILITY",
    }
    write_new(args.output / "summary.json", canonical(summary) + b"\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
