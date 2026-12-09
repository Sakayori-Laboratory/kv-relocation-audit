"""CPU-only checks: selection, immutable outputs, pairing, and trajectory metrics."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments/rebuttal_20261101/precision"
spec = importlib.util.spec_from_file_location("r1_common_test", HERE / "common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


NEEDS_A11_MANIFEST = unittest.skipUnless(
    (ROOT / c.OLD_MANIFEST).is_file(),
    "needs the A11 manifest, which is not part of the public release")


class PrecisionCPU(unittest.TestCase):
    @NEEDS_A11_MANIFEST
    def test_selection(self):
        old = c.load(ROOT / c.OLD_MANIFEST)
        a, controls = c.selected_cases(old)
        b, _ = c.selected_cases(old)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 60)
        self.assertEqual(len(controls), 3)
        self.assertFalse({r["dataset_index"] for r in a} & {r["dataset_index"] for r in controls})
        lens = sorted(x["prompt_length"] for x in old["selection"]["control_cases"])
        self.assertEqual([x["prompt_length"] for x in controls], [lens[0], lens[len(lens)//2], lens[-1]])

    def test_create_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.json"
            c.create(p, {"one": 1})
            with self.assertRaises(FileExistsError):
                c.create(p, {"two": 2})
            self.assertEqual(c.load(p), {"one": 1})

    def test_metrics(self):
        ref = list(range(64))
        self.assertTrue(c.sequence_metrics(ref, ref)["em"]["64"])
        cand = ref.copy(); cand[5] = -1
        m = c.sequence_metrics(ref, cand)
        self.assertEqual(m["first_mismatch"], 6)
        self.assertTrue(m["em"]["4"])
        self.assertFalse(m["em"]["16"])
        self.assertEqual(m["token_agreement"], 63/64)
        with self.assertRaises(ValueError):
            c.sequence_metrics(ref[:-1], ref)

    @NEEDS_A11_MANIFEST
    def test_manifest_inputs(self):
        hashes = c.source_hashes()
        self.assertIn(c.OLD_RUNNER, hashes)
        self.assertIn(c.OLD_MANIFEST, hashes)
        self.assertIn("experiments/rebuttal_20261101/precision/run.py", hashes)
        self.assertIn("experiments/rebuttal_20261101/precision/analyze.py", hashes)
        self.assertIn("experiments/rebuttal_20261101/precision/PROTOCOL.md", hashes)


if __name__ == "__main__":
    unittest.main()
