#!/usr/bin/env python3
"""Runs only inside the isolated container; the host-side interface must not call this file directly to run candidate code."""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


PYTHON_DRIVER = '''from pathlib import Path
import json
import traceback

def run():
    ns = {"__name__": "candidate"}
    try:
        exec(compile(Path("candidate.py").read_text(), "candidate.py", "exec"), ns)
        exec(compile(Path("test.py").read_text(), "test.py", "exec"), ns)
    except BaseException as exc:
        Path("completed.json").write_text(json.dumps({"passed": False, "exception": type(exc).__name__}))
        traceback.print_exc()
        return 1
    Path("completed.json").write_text(json.dumps({"passed": True, "exception": None}))
    return 0

raise SystemExit(run())
'''


def child_limits(cpu_seconds: int, file_bytes: int) -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def run_payload(payload: dict, work: Path) -> dict:
    if not Path("/.dockerenv").exists() or os.getuid() == 0:
        raise RuntimeError("refusing execution outside the non-root Docker sandbox")
    mode = payload["test_spec"]["mode"]
    candidate = payload["candidate_code"]
    entry_point = payload["entry_point"]
    timeout = float(payload.get("test_timeout_seconds", 15.0))
    if not 0.1 <= timeout <= 120:
        raise ValueError("invalid test timeout")
    if not entry_point.isidentifier() or len(candidate.encode()) > 1024 * 1024:
        raise ValueError("invalid candidate input")
    spec = payload["test_spec"]
    work.mkdir(parents=True, exist_ok=False)
    if mode == "python":
        write_text(work / "candidate.py", candidate)
        write_text(work / "test.py", spec.get("test_setup", "") + "\n" + spec["test_code"])
        write_text(work / "execute.py", PYTHON_DRIVER)
        command = [sys.executable, "-I", "-u", "execute.py"]
    elif mode == "quixbugs_pytest":
        # Keep the authors' test semantics intact; only the imported python_programs/<entry>.py is replaced by the candidate.
        write_text(work / "python_programs" / f"{entry_point}.py", candidate)
        write_text(work / "python_programs" / "__init__.py", "")
        write_text(work / "python_testcases" / f"test_{entry_point}.py", spec["test_code"])
        write_text(work / "python_testcases" / "load_testdata.py", spec["load_testdata_code"])
        write_text(work / "json_testcases" / f"{entry_point}.json", spec["json_testcases"])
        write_text(work / "conftest.py", spec["conftest_code"])
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   "--junitxml=pytest_report.xml", f"python_testcases/test_{entry_point}.py"]
    else:
        raise ValueError("unsupported test mode")
    env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "HOME": "/tmp"}
    if mode == "quixbugs_pytest":
        # The authors' pytest files import load_testdata by bare name; all paths are inside the temporary container directory.
        env["PYTHONPATH"] = str(work) + ":" + str(work / "python_testcases")
    started = time.monotonic()
    timed_out = False
    with (work / "process.log").open("wb") as log:
        try:
            completed = subprocess.run(
                command, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, timeout=timeout, check=False,
                preexec_fn=lambda: child_limits(max(1, int(timeout)), 16 * 1024 * 1024),
            )
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            timed_out, returncode = True, None
    result = {"passed": False, "status": "timeout" if timed_out else "fail",
              "returncode": returncode, "test_seconds": time.monotonic() - started,
              "test_mode": mode, "test_count": None, "skipped_tests": 0, "executed_tests": None,
              "expected_author_skips": int(spec.get("expected_author_skips", 0)), "exception": None}
    if not timed_out and mode == "python":
        marker = work / "completed.json"
        if marker.exists():
            marker_data = json.loads(marker.read_text())
            result["passed"] = bool(returncode == 0 and marker_data.get("passed") is True)
            result["exception"] = marker_data.get("exception")
        else:
            result["exception"] = "MissingCompletionMarker"
    elif not timed_out and mode == "quixbugs_pytest":
        report = work / "pytest_report.xml"
        if report.exists():
            tree = ET.parse(report).getroot()
            suites = [tree] if tree.tag == "testsuite" else tree.findall("testsuite")
            result["test_count"] = sum(int(x.get("tests", 0)) for x in suites)
            errors = sum(int(x.get("errors", 0)) + int(x.get("failures", 0)) for x in suites)
            skipped = sum(int(x.get("skipped", 0)) for x in suites)
            result["skipped_tests"] = skipped
            result["executed_tests"] = result["test_count"] - skipped
            result["passed"] = bool(returncode == 0 and result["executed_tests"] > 0 and errors == 0
                                    and skipped == result["expected_author_skips"])
        else:
            result["exception"] = "MissingPytestReport"
    if result["passed"]:
        result["status"] = "pass"
    # Execution output and test source are not returned; the log length is used only as an overflow check.
    result["log_bytes"] = (work / "process.log").stat().st_size
    return result


def main() -> None:
    payload = json.loads(Path("/input/payload.json").read_text())
    result = run_payload(payload, Path("/tmp/functional-work"))
    print(json.dumps({"schema": "functional-sandbox-result-v1", **result}, sort_keys=True))


if __name__ == "__main__":
    main()
