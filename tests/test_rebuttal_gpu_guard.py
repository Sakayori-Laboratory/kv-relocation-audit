import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("quality_gpu_guard", ROOT / "experiments/rebuttal_20261101/gpu_quality_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class GPUSharingTests(unittest.TestCase):
    def check(self, rows, *, utilization=0, allow_self=False):
        gpu = f"1, {guard.GPU_UUID}, RTX PRO 6000, 97887, 885, {utilization}\n"
        with patch.object(guard.subprocess, "check_output", side_effect=[gpu, rows]), patch.object(guard.os, "getpid", return_value=99):
            return guard.snapshot(allow_self=allow_self)

    def test_only_authorized_background_is_allowed(self):
        row = f"{guard.GPU_UUID}, {guard.ALLOWED_PID}, {guard.ALLOWED_PROCESS}, 862\n"
        result = self.check(row)
        self.assertFalse(result["exclusive_gpu"])
        self.assertEqual(result["unexpected_processes"], [])

    def test_expanded_background_is_rejected(self):
        row = f"{guard.GPU_UUID}, {guard.ALLOWED_PID}, {guard.ALLOWED_PROCESS}, 2049\n"
        with self.assertRaises(RuntimeError):
            self.check(row)

    def test_other_process_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.check(f"{guard.GPU_UUID}, 123, python, 100\n")

    def test_own_gpu_activity_is_not_misidentified(self):
        result = self.check(f"{guard.GPU_UUID}, 99, python, 16000\n", utilization=95, allow_self=True)
        self.assertTrue(result["exclusive_gpu"])
        with self.assertRaises(RuntimeError):
            self.check("", utilization=95)


if __name__ == "__main__":
    unittest.main()
