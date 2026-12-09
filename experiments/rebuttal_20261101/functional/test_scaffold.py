"""Standard-library tests: only hand-written fixtures and mocked processes; no candidate code runs and no GPU is used."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import prepare_data as data
import sandbox


IMAGE = "sha256:" + "a" * 64


class PreparationTests(unittest.TestCase):
    def fixture(self):
        return data.make_pair("Fixture/0", "fixture", "\ndef example(x):\n    return x - 1\n",
                              "def example(x):\n    return x + 1\n", "example",
                              {"mode": "python", "test_code": "assert example(1) == 2"}, "engineering_selected")

    def test_split_manifest_contains_no_gold_or_tests(self):
        public, private = self.fixture()
        self.assertEqual(set(public), data.GENERATOR_FIELDS)
        self.assertNotIn("reference_code", public)
        self.assertNotIn("test_spec", public)
        self.assertIn("reference_code", private)
        n = public["oracle_common_prefix_chars"]
        self.assertEqual(public["source_code"][:n], private["reference_code"][:n])
        self.assertNotEqual(public["source_code"][n:], private["reference_code"][n:])

    def test_generator_rejects_secret_fields(self):
        public, private = self.fixture()
        public["reference_code"] = private["reference_code"]
        with self.assertRaises(ValueError):
            data.validate_generator_record(public)

    def test_source_digest_is_checked(self):
        public, _ = self.fixture()
        public["source_code"] += "# changed"
        with self.assertRaises(ValueError):
            data.validate_generator_record(public)

    def test_no_future_or_no_difference_rejected(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            data.make_pair("x", "x", "def example(x): return x", "def example(x): return x", "example", {}, "x")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            data.make_pair("x", "x", "def example(x): return x+1", "def example(x): return x", "example", {}, "x")

    def test_exclusive_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.json"
            data.write_new(path, b"{}")
            with self.assertRaises(FileExistsError):
                data.write_new(path, b"overwrite")
            self.assertEqual(path.read_bytes(), b"{}")

    def test_rejects_archive_path_traversal_without_extracting(self):
        memory = io.BytesIO()
        with tarfile.open(fileobj=memory, mode="w:gz") as tar:
            member = tarfile.TarInfo("root/../../escape.py")
            member.size = 1
            tar.addfile(member, io.BytesIO(b"x"))
        with self.assertRaises(RuntimeError):
            data.read_archive(memory.getvalue())


class SandboxTests(unittest.TestCase):
    def test_command_disables_network_and_privileges(self):
        command = sandbox.docker_command(IMAGE, Path("/tmp/input with spaces"), "kv-functional-" + "b" * 32, 15)
        for required in ["--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534",
                         "--pids-limit=64", "--memory=1g", "--memory-swap=1g", "--pull=never"]:
            self.assertIn(required, command)
        self.assertNotIn("--privileged", command)
        self.assertFalse(any("docker.sock" in part or ".ssh" in part for part in command))

    def test_mutable_image_tag_rejected(self):
        with self.assertRaises(ValueError):
            sandbox.preflight("python:latest")

    def test_host_execution_never_used(self):
        with mock.patch.object(subprocess, "run", side_effect=PermissionError("daemon unavailable")) as run:
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.preflight(IMAGE)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][0], "docker")

    def test_preflight_checks_image_identity(self):
        with mock.patch.object(subprocess, "run", side_effect=[
            subprocess.CompletedProcess([], 0, json.dumps("test-version"), ""),
            subprocess.CompletedProcess([], 0, "sha256:" + "0" * 64, ""),
        ]):
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.preflight(IMAGE)

    def test_safe_container_names_and_mounts(self):
        for name in ["another-users-container", "kv-functional-../../x"]:
            with self.assertRaises(ValueError):
                sandbox.docker_command(IMAGE, Path("/tmp/input"), name, 15)
        with self.assertRaises(ValueError):
            sandbox.docker_command(IMAGE, Path("/tmp/input,readonly=false"), "kv-functional-" + "b" * 32, 15)


if __name__ == "__main__":
    unittest.main()
