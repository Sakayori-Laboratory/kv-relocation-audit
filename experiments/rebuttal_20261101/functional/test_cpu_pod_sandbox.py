"""CPU-only structural tests of the sandbox backend; no chroot is created, no candidate runs and no cloud is contacted."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import cpu_pod_sandbox as sandbox
import cpu_pod_worker as worker

class CpuPodTests(unittest.TestCase):
    def test_refuses_nonpod_or_nonroot(self):
        with mock.patch.object(sandbox.sys,"platform","darwin"):
            with self.assertRaises(sandbox.SandboxUnavailable):
                sandbox.require_pod()

    def test_generic_roots_forbidden(self):
        for path in ("/", "/tmp", "/root", "/workspace", "/tmp/another-project"):
            with self.assertRaises(ValueError):
                sandbox.require_dedicated_root(path)

    def test_syscall_policy_covers_major_escape_paths(self):
        for name in ("socket","socketpair","connect","clone","clone3","execve","execveat", "chroot",
                     "mount","unshare","setns","kill","ptrace","io_uring_setup","pidfd_getfd","bpf","setuid"):
            self.assertIn(name,worker.DENIED_SYSCALLS)
        self.assertTrue(worker.REQUIRED_DENIALS.issubset(worker.DENIED_SYSCALLS))
        self.assertFalse(set(worker.ALLOWED_SYSCALLS).intersection(worker.DENIED_SYSCALLS))

    def test_case_only_mounts_task_material(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(sandbox.os,"chown") as chown:
            root=Path(temp)
            sandbox.prepare_case(root,{"candidate_code":"def f(): return 1", "entry_point":"f",
                "test_spec":{"mode":"python","test_code":"assert f()==1"},"test_timeout_seconds":15})
            self.assertEqual((root/"input/candidate.py").read_text(),"def f(): return 1")
            self.assertFalse((root/"proc").exists())
            self.assertFalse((root/"root").exists())
            self.assertFalse((root/"input/test.py").stat().st_mode & 0o222)
            chown.assert_called_once_with(root/"tmp",65534,65534)

    def test_invalid_entry_and_modes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                sandbox.prepare_case(Path(temp),{"candidate_code":"", "entry_point":"../../escape",
                    "test_spec":{"mode":"python"}})

    def test_pytest_recorder_tracks_author_skips(self):
        recorder=worker.PytestRecorder()
        recorder.pytest_collection_finish(type("S",(),{"items":[1,2,3]})())
        recorder.pytest_runtest_logreport(type("R",(),{"skipped":False,"failed":False,"when":"call","passed":True})())
        recorder.pytest_runtest_logreport(type("R",(),{"skipped":True,"failed":False,"when":"setup","passed":False})())
        self.assertEqual((recorder.collected,recorder.call_passes,recorder.skips,recorder.failures),(3,1,1,0))

if __name__=="__main__":
    unittest.main()
