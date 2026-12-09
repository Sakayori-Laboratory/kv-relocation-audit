"""CPU-only admission/identity tests; no tokenizer, model, or sandbox execution."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import prepare_manifest as p


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(p.canonical(value))


def controls():
    env = {"backend": p.CPU_BACKEND, "runtime_fingerprint": "a"*64,
           "pod_id": "fixture-pod", "python": "3.12.3",
           "worker_sha256": p.file_hash(p.DIRECTORY/"cpu_pod_worker.py"),
           "backend_sha256": p.file_hash(p.DIRECTORY/"cpu_pod_sandbox.py")}
    ref = {"schema": "functional-reference-controls-v1", "phase": "engineering",
           "tasks": 20, "passed": 20, "all_passed": True, "failed_task_ids": [],
           "preparation_receipt_sha256": "b"*64, "sandbox": env}
    required = {"pass": "pass", "failure": "fail", "exception": "fail",
                "timeout": "timeout", "isolation": "pass"}
    safety = {"schema": "functional-cpu-pod-safety-controls-v1", "sandbox": copy.deepcopy(env),
              "all_passed": True,
              "source_hashes": {name: p.file_hash(p.DIRECTORY/name) for name in
                                ("cpu_pod_worker.py", "cpu_pod_sandbox.py", "check_cpu_pod_safety.py")},
              "controls": [{"name": name, "expected": status, "result": {"status": status},
                            "control_passed": True} for name, status in required.items()]}
    ids = [f"QuixBugs/test-{i}" for i in range(20)]
    return ref, safety, ids


def pilot_fixture(root):
    ids = [f"QuixBugs/test-{i}" for i in range(20)]
    original = {"protocol_id": "rebuttal-r3-functional-engineering-v1", "phase": "engineering",
                "model_id": "Qwen/Qwen2.5-7B-Instruct", "model_revision": p.MODEL_REVISION,
                "model_files": {"weight": "a"*64}, "source_hashes": {"runner.py": "b"*64},
                "sandbox": {"backend": p.CPU_BACKEND, "runtime_fingerprint": "c"*64},
                "execution": {"paths": p.PATHS, "max_new_tokens": 512},
                "external_evidence": {"preparation_receipt_sha256": "d"*64,
                                      "generation_inputs_sha256": "e"*64},
                "controls": [{"task_id": ids[0]}, {"task_id": ids[-1]}],
                "cases": [{"task_id": task_id} for task_id in ids]}
    original["fingerprint"] = p.digest(p.canonical(original))
    mp = root/"engineering_manifest.json"
    write(mp, original)
    current = copy.deepcopy(original)
    current.update(phase="formal", protocol_id="rebuttal-r3-functional-formal-v1")
    counts = {path: 0 for path in p.PATHS}
    receipts = []
    for i, task_id in enumerate(ids):
        row = {"task_id": task_id, "fingerprint": original["fingerprint"],
               "generation_sha256": "f"*64, "paths": {}}
        for path in p.PATHS:
            passed = i < 10 if path == "pf_one_chunk" else i < 3
            row["paths"][path] = {"passed": passed, "status": "pass" if passed else "fail"}
            counts[path] += int(passed)
        relative = "cases/"+hashlib.sha256(task_id.encode()).hexdigest()[:20]+".json"
        write(root/relative, row)
        receipts.append({"path": relative, "sha256": p.file_hash(root/relative)})
    summary = {"schema": "functional-outcome-summary-v1", "phase": "engineering", "tasks": 20,
               "decision": "ALLOW_FORMAL_FREEZE", "fingerprint": original["fingerprint"],
               "manifest_sha256": p.file_hash(mp), "sandbox": original["sandbox"],
               "cases": receipts, "passed_by_path": counts, "pf_one_chunk_passed": 10}
    sp = root/"summary.json"
    write(sp, summary)
    return sp, mp, current, ids


class PrepareManifestTests(unittest.TestCase):
    def test_complete_cpu_controls_pass(self):
        ref, safety, ids = controls()
        p.validate_cpu_controls(ref, safety, "engineering", "b"*64, ids)

    def test_incomplete_or_vacuous_controls_rejected(self):
        for field, value in (("tasks", 0), ("passed", 19), ("all_passed", 1),
                             ("failed_task_ids", ["QuixBugs/failure"]), ("phase", "formal")):
            ref, safety, ids = controls()
            ref[field] = value
            with self.assertRaises(ValueError):
                p.validate_cpu_controls(ref, safety, "engineering", "b"*64, ids)

    def test_different_runtime_or_old_worker_rejected(self):
        ref, safety, ids = controls()
        safety["sandbox"]["runtime_fingerprint"] = "f"*64
        with self.assertRaises(ValueError):
            p.validate_cpu_controls(ref, safety, "engineering", "b"*64, ids)
        ref, safety, ids = controls()
        ref["sandbox"]["worker_sha256"] = safety["sandbox"]["worker_sha256"] = "f"*64
        with self.assertRaises(ValueError):
            p.validate_cpu_controls(ref, safety, "engineering", "b"*64, ids)

    def test_missing_or_old_safety_fixture_rejected(self):
        ref, safety, ids = controls()
        safety["controls"].pop()
        with self.assertRaises(ValueError):
            p.validate_cpu_controls(ref, safety, "engineering", "b"*64, ids)
        ref, safety, ids = controls()
        safety["source_hashes"]["check_cpu_pod_safety.py"] = "f"*64
        with self.assertRaises(ValueError):
            p.validate_cpu_controls(ref, safety, "engineering", "b"*64, ids)

    def test_reference_case_hashes_and_exact_population(self):
        ref, _, ids = controls()
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp)/"summary.json"
            ref["cases"] = []
            for task_id in ids:
                row = {"task_id": task_id, "control_passed": True,
                       "reference": {"passed": True, "test_spec_sha256": "a"*64},
                       "buggy": {"passed": False, "test_spec_sha256": "a"*64}}
                relative = task_id.replace("/", "__")+".json"
                write(Path(tmp)/relative, row)
                ref["cases"].append({"task_id": task_id, "path": relative,
                                     "sha256": p.file_hash(Path(tmp)/relative)})
            p.validate_reference_receipts(summary_path, ref, ids)
            ref["cases"].pop()
            with self.assertRaises(ValueError):
                p.validate_reference_receipts(summary_path, ref, ids)

    def test_complete_matching_pilot_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            sp, mp, current, ids = pilot_fixture(Path(tmp))
            p.validate_pilot(sp, mp, current, ids)

    def test_pilot_model_source_data_execution_and_sandbox_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            sp, mp, current, ids = pilot_fixture(Path(tmp))
            for field in ("model_files", "source_hashes", "execution", "sandbox"):
                changed = copy.deepcopy(current)
                changed[field]["foreign"] = True
                with self.assertRaises(ValueError):
                    p.validate_pilot(sp, mp, changed, ids)
            changed = copy.deepcopy(current)
            changed["external_evidence"]["preparation_receipt_sha256"] = "0"*64
            with self.assertRaises(ValueError):
                p.validate_pilot(sp, mp, changed, ids)

    def test_pilot_formal_summary_or_missing_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            sp, mp, current, ids = pilot_fixture(Path(tmp))
            original = json.loads(sp.read_text())
            for field, value in (("phase", "formal"), ("tasks", 19),
                                 ("cases", original["cases"][:-1]),
                                 ("manifest_sha256", "0"*64), ("pf_one_chunk_passed", 20)):
                changed = copy.deepcopy(original)
                changed[field] = value
                write(sp, changed)
                with self.assertRaises(ValueError):
                    p.validate_pilot(sp, mp, current, ids)

    def test_pilot_case_content_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            sp, mp, current, ids = pilot_fixture(Path(tmp))
            summary = json.loads(sp.read_text())
            path = Path(tmp)/summary["cases"][0]["path"]
            row = json.loads(path.read_text())
            row["paths"].pop("suffix50")
            write(path, row)
            with self.assertRaises(ValueError):
                p.validate_pilot(sp, mp, current, ids)
            summary["cases"][0]["sha256"] = p.file_hash(path)
            write(sp, summary)
            with self.assertRaises(ValueError):
                p.validate_pilot(sp, mp, current, ids)


if __name__ == "__main__":
    unittest.main()
