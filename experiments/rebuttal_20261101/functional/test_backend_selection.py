"""CPU-only tests of backend routing; the isolation interface is mocked and no model, Docker or candidate code runs."""
import argparse
import contextlib
import io
from pathlib import Path
import unittest
from unittest import mock

import check_controls as controls
import evaluate_outputs as outcomes


class BackendSelectionTests(unittest.TestCase):
    def test_requires_one_explicit_backend(self):
        for kwargs in ({}, {"image_id":"sha256:a", "runtime_root":Path("/runtime")}):
            with self.assertRaises(ValueError):
                controls.select_backend(**kwargs)

    def test_cpu_does_not_import_or_launch_docker(self):
        module=object()
        with mock.patch.object(controls.importlib,"import_module",return_value=module) as imports:
            backend,target=controls.select_backend(runtime_root="/tmp/kv-functional-runtime-test")
        self.assertIs(backend,module)
        self.assertEqual(target,Path("/tmp/kv-functional-runtime-test"))
        imports.assert_called_once_with("cpu_pod_sandbox")

    def test_explicit_docker_does_not_select_cpu(self):
        module=object()
        with mock.patch.object(controls.importlib,"import_module",return_value=module) as imports:
            backend,target=controls.select_backend(image_id="sha256:"+"a"*64)
        self.assertIs(backend,module)
        self.assertEqual(target,"sha256:"+"a"*64)
        imports.assert_called_once_with("sandbox")

    def test_backend_import_failure_has_no_fallback(self):
        with mock.patch.object(controls.importlib,"import_module",side_effect=ImportError("unavailable")) as imports:
            with self.assertRaises(ImportError):
                controls.select_backend(runtime_root="/runtime")
        self.assertEqual(imports.call_count,1)

    def test_cli_is_mutually_exclusive_and_required(self):
        parser=argparse.ArgumentParser()
        controls.add_backend_arguments(parser)
        with contextlib.redirect_stderr(io.StringIO()):
            for arguments in ([],["--runtime-root","/runtime","--image-id","sha256:a"]):
                with self.assertRaises(SystemExit):
                    parser.parse_args(arguments)
        parsed=parser.parse_args(["--runtime-root","/runtime"])
        self.assertEqual(parsed.runtime_root,Path("/runtime"))
        self.assertIsNone(parsed.image_id)

    def test_backend_identity_matches_all_fields(self):
        identity={"backend":"cpu", "runtime_fingerprint":"x", "pod_id":"p", "worker_sha256":"w"}
        outcomes.require_same_backend(dict(identity),identity)
        for field in identity:
            changed=dict(identity); changed[field]+="different"
            with self.assertRaises(ValueError):
                outcomes.require_same_backend(changed,identity)
        with self.assertRaises(ValueError):
            outcomes.require_same_backend({}, {})


if __name__=="__main__":
    unittest.main()
