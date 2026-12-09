#!/usr/bin/env python3
"""Pin the public repair data.  CPU-only construction: loads no tokenizer or model and executes no code from the data."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import re
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


OCTOPACK_COMMIT = "e17a8f6470264286bc6a52eb8263582083bf3bf6"
QUIXBUGS_COMMIT = "4257f44b0ff1181dedaedee6a447e133219fcebf"
SELECTION_NAMESPACE = "rebuttal-functional-engineering-v2"
QUIXBUGS_PILOT_COUNT = 20
# Before any reference test or model forward pass, conservatively exclude tasks that obviously overlap in meaning.
# Related algorithms are not the same task; the retained pool is not claimed to be fully independent at the level of algorithm classes.
SEMANTIC_EXCLUSIONS = {
    "gcd": "HumanEvalFix/13 greatest_common_divisor",
    "is_valid_parenthesization": "HumanEvalFix/56 and /61 correct_bracketing",
    "to_base": "HumanEvalFix/44 change_base",
    "get_factors": "HumanEvalFix/25 factorize",
    "sieve": "HumanEvalFix/96 count_up_to",
    "bucketsort": "HumanEvalFix/88 and /116 sort_array; conservative sorting-family exclusion",
    "quicksort": "HumanEvalFix/88 and /116 sort_array; conservative sorting-family exclusion",
    "mergesort": "HumanEvalFix/88 and /116 sort_array; conservative sorting-family exclusion",
    "kheapsort": "HumanEvalFix/88 and /116 sort_array; conservative sorting-family exclusion",
}
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
SOURCE_SPECS = {
    "humanevalpack.jsonl": {
        "url": f"https://raw.githubusercontent.com/bigcode-project/octopack/{OCTOPACK_COMMIT}/evaluation/create/humaneval-x/data/python/data/humanevalpack.jsonl",
        "sha256": "b1376d72be4bd016a62ad043d9de3846edb8d63edf1222da802a31330c14c3a7",
        "bytes": 537907,
    },
    "octopack.LICENSE": {
        "url": f"https://raw.githubusercontent.com/bigcode-project/octopack/{OCTOPACK_COMMIT}/LICENSE",
        "sha256": "3b7c23d92d638156be8b3fbb40b702fe2585dd540f5c0d9de0ee5542145416e8",
        "bytes": 1068,
    },
    "quixbugs.tar.gz": {
        "url": f"https://codeload.github.com/jkoppel/QuixBugs/tar.gz/{QUIXBUGS_COMMIT}",
        "sha256": "b9f87db002c152e579f9fab860417b122ad9d7e6240f311dbf49082965151b1f",
        "bytes": 458188,
    },
}
GENERATOR_FIELDS = {
    "task_id", "dataset", "entry_point", "instruction", "source_code",
    "oracle_common_prefix_chars", "source_sha256", "split_role",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def write_new(path: Path, content: bytes, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(content)
    path.chmod(0o600 if private else 0o644)


def download_source(directory: Path, name: str, spec: dict[str, Any]) -> bytes:
    path = directory / name
    if path.exists():
        payload = path.read_bytes()
    else:
        request = urllib.request.Request(spec["url"], headers={"User-Agent": "kv-functional-preparation/1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read(MAX_DOWNLOAD_BYTES + 1)
        if len(payload) > MAX_DOWNLOAD_BYTES:
            raise RuntimeError(f"source exceeds download limit: {name}")
    if len(payload) != spec["bytes"] or digest(payload) != spec["sha256"]:
        raise RuntimeError(f"pinned source mismatch: {name}")
    if not path.exists():
        write_new(path, payload)
    return payload


def prefix_length(left: str, right: str) -> int:
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def make_pair(task_id: str, dataset: str, old_code: str, gold_code: str,
              entry_point: str, test: dict[str, Any], split_role: str) -> tuple[dict, dict]:
    if not re.fullmatch(r"[A-Za-z_]\w*", entry_point):
        raise ValueError("invalid_entry_point")
    # Strip leading whitespace of the module uniformly, which removes the extra blank line in the corrected QuixBugs files.
    # Function bodies, identifiers, operators and model outputs are untouched; the hash of the original file is stored separately.
    old_code, gold_code = old_code.lstrip(), gold_code.lstrip()
    ast.parse(gold_code)
    common = prefix_length(old_code, gold_code)
    if old_code == gold_code:
        raise ValueError("identical_old_and_gold")
    if common < 16:
        raise ValueError("common_prefix_shorter_than_16_characters")
    if common >= len(gold_code):
        raise ValueError("gold_has_no_nonempty_continuation")
    public = {
        "task_id": task_id, "dataset": dataset, "entry_point": entry_point,
        "instruction": f"Fix bugs in {entry_point}. Preserve the function interface and return the corrected Python code.",
        "source_code": old_code, "source_sha256": digest(old_code.encode()),
        "oracle_common_prefix_chars": common, "split_role": split_role,
    }
    private = {
        "task_id": task_id, "dataset": dataset, "entry_point": entry_point,
        "source_sha256": public["source_sha256"], "reference_code": gold_code,
        "reference_sha256": digest(gold_code.encode()), "test_spec": test,
        "test_spec_sha256": digest(canonical(test)),
        "source_file_sha256": digest(old_code.encode()),
    }
    validate_generator_record(public)
    return public, private


def validate_generator_record(record: dict[str, Any]) -> None:
    if set(record) != GENERATOR_FIELDS:
        raise ValueError("generation input contains unexpected fields")
    if digest(record["source_code"].encode()) != record["source_sha256"]:
        raise ValueError("source code digest mismatch")
    common = record["oracle_common_prefix_chars"]
    if not isinstance(common, int) or not 0 < common < len(record["source_code"]):
        raise ValueError("invalid character prefix boundary")


def humaneval_pairs(raw: bytes) -> tuple[list[dict], list[dict], list[dict]]:
    records = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if len(records) != 164 or len({r["task_id"] for r in records}) != 164:
        raise RuntimeError("HumanEvalPack expected 164 unique tasks")
    public, private, rejected = [], [], []
    for row in sorted(records, key=lambda r: int(r["task_id"].split("/")[-1])):
        try:
            p, q = make_pair(
                "HumanEvalFix/" + row["task_id"].split("/")[-1], "humanevalfix-python",
                row["prompt"] + row["buggy_solution"],
                row["prompt"] + row["canonical_solution"], row["entry_point"],
                {"mode": "python", "test_code": row["test"],
                 "test_setup": row.get("test_setup", "")}, "formal_candidate",
            )
            public.append(p); private.append(q)
        except (ValueError, SyntaxError) as error:
            rejected.append({"task_id": row["task_id"], "reason": str(error).splitlines()[0]})
    return public, private, rejected


def read_archive(raw: bytes) -> dict[str, bytes]:
    """Read only the selected small text files; nothing is unpacked to the filesystem and symbolic links are not followed."""
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise RuntimeError("unsafe archive path")
            if not member.isfile() or len(path.parts) < 2:
                continue
            relative = "/".join(path.parts[1:])
            if not (relative in {"LICENSE", "conftest.py"} or relative.startswith(
                    ("python_programs/", "correct_python_programs/", "python_testcases/", "json_testcases/"))):
                continue
            if not relative.endswith((".py", ".json")) and relative != "LICENSE":
                continue
            if member.size > 1024 * 1024:
                raise RuntimeError("oversized source member")
            handle = archive.extractfile(member)
            if handle is None:
                raise RuntimeError("missing archive payload")
            files[relative] = handle.read()
    return files


def quixbugs_pairs(raw: bytes) -> tuple[list[dict], list[dict], list[dict], dict]:
    files = read_archive(raw)
    names = sorted(Path(p).stem for p in files if p.startswith("json_testcases/") and p.endswith(".json"))
    public, private, rejected = [], [], []
    for name in names:
        if name in SEMANTIC_EXCLUSIONS:
            rejected.append({"task_id": f"QuixBugs/{name}",
                             "reason": "pre-outcome semantic overlap: " + SEMANTIC_EXCLUSIONS[name]})
            continue
        try:
            test_path = f"python_testcases/test_{name}.py"
            test_code = files[test_path].decode()
            # Use the original pytest tests, keeping details such as the tuple conversion in hanoi and approx in sqrt.
            p, q = make_pair(
                f"QuixBugs/{name}", "quixbugs-python",
                files[f"python_programs/{name}.py"].decode(),
                files[f"correct_python_programs/{name}.py"].decode(), name,
                {"mode": "quixbugs_pytest", "test_code": test_code,
                 "json_testcases": files[f"json_testcases/{name}.json"].decode(),
                 "load_testdata_code": files["python_testcases/load_testdata.py"].decode(),
                 "conftest_code": files["conftest.py"].decode(),
                 "expected_author_skips": 1 if name in {"knapsack", "levenshtein"} else 0}, "engineering_pool",
            )
            # The first engineering version admits only tasks with standalone JSON cases; tasks that need graph nodes or helper modules are not in the candidate pool.
            tree = ast.parse(p["source_code"])
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level:
                    raise ValueError("relative_import_requires_adapter")
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(("python_programs", "correct_python_programs", "node")):
                    raise ValueError("project_import_requires_adapter")
            public.append(p); private.append(q)
        except (ValueError, SyntaxError, KeyError) as error:
            rejected.append({"task_id": f"QuixBugs/{name}", "reason": str(error).splitlines()[0]})
    score = lambda r: digest((SELECTION_NAMESPACE + "\0" + r["task_id"]).encode())
    public.sort(key=lambda r: (score(r), r["task_id"]))
    chosen = public[:QUIXBUGS_PILOT_COUNT]
    chosen_ids = {r["task_id"] for r in chosen}
    for row in public:
        row["split_role"] = "engineering_selected" if row["task_id"] in chosen_ids else "engineering_reserve"
    private_by_id = {r["task_id"]: r for r in private}
    private = [private_by_id[r["task_id"]] for r in public]
    metadata = {
        "eligible": len(public), "selected": len(chosen),
        "selected_task_ids": [r["task_id"] for r in chosen],
        "selection_namespace": SELECTION_NAMESPACE,
        "complete_eligible_order": [r["task_id"] for r in public],
        "license": "MIT", "license_sha256": digest(files["LICENSE"]),
        "pre_outcome_semantic_exclusions": SEMANTIC_EXCLUSIONS,
        "source_file_hashes": {k: digest(v) for k, v in sorted(files.items())},
    }
    if len(chosen) != QUIXBUGS_PILOT_COUNT:
        raise RuntimeError(f"need {QUIXBUGS_PILOT_COUNT} structurally eligible engineering tasks, got {len(chosen)}")
    return public, private, rejected, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output directory; an existing sources cache may be reused, prepared is never overwritten")
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / "prepared").exists():
        raise SystemExit("prepared directory already exists; use a new output directory")
    sources = {name: download_source(output / "sources", name, spec) for name, spec in SOURCE_SPECS.items()}
    hp, hq, hr = humaneval_pairs(sources["humanevalpack.jsonl"])
    qp, qq, qr, qm = quixbugs_pairs(sources["quixbugs.tar.gz"])
    public, private = hp + qp, hq + qq
    # A fully duplicated source would break independence, so stop; different origins still do not guarantee that the tasks are independent in meaning.
    formal_hashes = {r["source_sha256"] for r in hp}
    if formal_hashes.intersection(r["source_sha256"] for r in qp):
        raise RuntimeError("exact source overlap between engineering and formal pools")
    prepared = output / "prepared"
    public_bytes = b"".join(canonical(r) + b"\n" for r in public)
    private_bytes = b"".join(canonical(r) + b"\n" for r in private)
    write_new(prepared / "generation_inputs.jsonl", public_bytes)
    write_new(prepared / "evaluation_private.jsonl", private_bytes, private=True)
    summary = {
        "schema": "functional-cpu-preparation-v3", "status": "CPU_PREPARATION_NOT_MODEL_PROTOCOL_FREEZE",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_forward_performed": False, "reference_tests_executed": False,
        "tokenizer_geometry_validated": False,
        "source_pins": {"octopack": OCTOPACK_COMMIT, "quixbugs": QUIXBUGS_COMMIT},
        "source_specs": SOURCE_SPECS, "humanevalfix_eligible": len(hp),
        "humanevalfix_rejected": hr, "quixbugs": qm, "quixbugs_rejected": qr,
        "generation_inputs_sha256": digest(public_bytes),
        "evaluation_private_sha256": digest(private_bytes),
        "builder_sha256": digest(Path(__file__).read_bytes()),
        "normalization": "leading module whitespace removed symmetrically; no body rewriting",
        "outstanding_checks": ["tokenizer-native oracle span", "sandbox preflight", "reference and buggy test controls", "semantic cross-dataset overlap", "engineering protocol freeze"],
    }
    write_new(prepared / "preparation_receipt.json", canonical(summary) + b"\n")
    print(json.dumps({"prepared": str(prepared), "formal_candidates": len(hp), "engineering_selected": qm["selected"], "model_forward": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
