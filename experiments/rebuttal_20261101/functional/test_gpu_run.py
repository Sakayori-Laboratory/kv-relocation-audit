"""CPU tests for the generator interface; never load a model or execute code."""

import importlib.util
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("functional_gpu_run", Path(__file__).with_name("gpu_run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def case():
    row = {"task_id": "task/0", "prefix_ids": [0, 1, 2, 3, 4], "span_ids": [1, 2, 3],
           "output_prefix_ids": [1, 2, 3], "N": 5, "L": 3, "source_start": 1}
    row["token_sha256"] = {k: run.digest(row[k]) for k in ("prefix_ids", "span_ids", "output_prefix_ids")}
    return row


class FunctionalGpuTests(unittest.TestCase):
    def test_valid_source_and_target_geometry(self):
        run.validate_case(case())

    def test_out_of_bounds_rejected(self):
        row = case(); row["source_start"] = 4
        with self.assertRaises(ValueError):
            run.validate_case(row)

    def test_token_digest_and_copy_identity_checked(self):
        row = case(); row["span_ids"][0] = 9
        with self.assertRaises(ValueError):
            run.validate_case(row)

    def test_reference_future_forbidden(self):
        row = case(); row["canonical_solution"] = "do not read"
        with self.assertRaises(ValueError):
            run.validate_case(row)

    def test_extractor_uses_only_closing_fence(self):
        self.assertEqual(run.extract_code("def f():\n    return 1\n```\nNotes", "closing_fence"),
                         "def f():\n    return 1\n")
        self.assertEqual(run.extract_code("bad code", "token_limit"), "bad code")

    def test_inline_backticks_are_not_closing_fences(self):
        for text in ('def f():\n    return "```"', 'value = "abc```def"',
                     '# Here is ```python', '```python\ndef f(): pass',
                     '    ```\n', '````\n'):
            self.assertIsNone(run.closing_fence_start(text))
            self.assertEqual(run.extract_code(text, "token_limit"), text)

    def test_independent_closing_fence_with_whitespace_and_crlf(self):
        for fence in ('```', '```\n', '  ``` \t\r\nNotes', '   ```\t\n'):
            text = 'def f():\n    return 1\n'+fence
            self.assertEqual(run.closing_fence_start(text), len('def f():\n    return 1\n'))
            self.assertEqual(run.extract_code(text, "closing_fence"), 'def f():\n    return 1\n')

    def test_actual_early_eos_is_separate_from_diagnostic_tail(self):
        row = case()
        sequence = list(range(64))
        text = 'def f():\n    return 1\n'
        path = {"diagnostic_ids_64": sequence, "diagnostic_sha256": run.digest(sequence),
                "generated_ids": sequence[:3], "generated_sha256": run.digest(sequence[:3]),
                "finish_reason": "eos", "eligible_for_functional_pass": True,
                "output_new_token_count": 3, "raw_generated_token_count_including_diagnostic_tail": 64,
                "stop_step": 4, "stop_token_id": 3, "raw_decoded_at_stop": text,
                "output_code": text, "output_code_sha256": hashlib.sha256(text.encode()).hexdigest()}
        value = {"fingerprint": "f", "task_id": row["task_id"], "is_control": False,
                 "passed": True, "token_sha256": row["token_sha256"],
                 "prefix_cache_unchanged": True,
                 "paths": {name: copy.deepcopy(path) for name in run.PATHS}}
        run.validate_result(value, row, "f", False)
        for field, bad in (("stop_step", 5), ("stop_token_id", 9),
                           ("raw_generated_token_count_including_diagnostic_tail", 3),
                           ("raw_decoded_at_stop", "different raw code")):
            changed = copy.deepcopy(value)
            changed["paths"]["tx_b1"][field] = bad
            with self.assertRaises(RuntimeError):
                run.validate_result(changed, row, "f", False)

    def test_trajectory_horizons(self):
        left = list(range(64)); right = list(left); right[7] = 99
        value = run.sequence_comparison(left, right)
        self.assertEqual(value["first_divergence"], 8)
        self.assertEqual(value["em"], {"1": True, "4": True, "16": False, "64": False})

    def test_evidence_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"receipt.json"
            run.create_json(path, {"a": 1})
            with self.assertRaises(FileExistsError):
                run.create_json(path, {"a": 2})
            self.assertEqual(run.load(path), {"a": 1})

    def test_control_resume_rejects_failure(self):
        row = case()
        value = {"fingerprint": "f", "task_id": row["task_id"], "is_control": True,
                 "passed": True, "token_sha256": row["token_sha256"],
                 "prefix_cache_unchanged": True, "correctness": {"exact": True}}
        run.validate_result(value, row, "f", True)
        value["correctness"]["exact"] = False
        with self.assertRaises(RuntimeError):
            run.validate_result(value, row, "f", True)


if __name__ == "__main__":
    unittest.main()
