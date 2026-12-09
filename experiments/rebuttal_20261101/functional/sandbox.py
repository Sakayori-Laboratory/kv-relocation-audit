#!/usr/bin/env python3
"""Docker isolation interface; stops if unavailable and never falls back to running on the host."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any


IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
ROOT = Path(__file__).resolve().parent


class SandboxUnavailable(RuntimeError):
    pass


def preflight(image_id: str) -> dict[str, Any]:
    if not IMAGE_ID_RE.fullmatch(image_id):
        raise ValueError("provide a local immutable sha256 image ID; tags are not accepted")
    try:
        info = subprocess.run(["docker", "info", "--format", "{{json .ServerVersion}}"],
                              check=True, capture_output=True, text=True, timeout=15)
        image = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image_id],
                               check=True, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as error:
        raise SandboxUnavailable("Docker unavailable or image missing; no host-execution fallback") from error
    if image.stdout.strip() != image_id:
        raise SandboxUnavailable("local image identity mismatch")
    return {"docker_server_version": json.loads(info.stdout), "image_id": image_id,
            "sandbox_entry_sha256": hashlib.sha256((ROOT / "sandbox_entry.py").read_bytes()).hexdigest()}


def docker_command(image_id: str, payload_dir: Path, name: str, test_timeout: float) -> list[str]:
    if not IMAGE_ID_RE.fullmatch(image_id) or not re.fullmatch(r"kv-functional-[0-9a-f]{32}", name):
        raise ValueError("invalid sandbox identity")
    if not 0.1 <= test_timeout <= 120:
        raise ValueError("invalid timeout")
    for mount in [payload_dir, ROOT]:
        if "," in str(mount) or "\n" in str(mount):
            raise ValueError("unsupported mount path")
    return [
        "docker", "run", "--rm", "--pull=never", "--name", name,
        "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--user=65534:65534", "--pids-limit=64", "--memory=1g", "--memory-swap=1g", "--cpus=1",
        "--ulimit=nofile=128:128", "--ulimit=core=0:0", "--log-driver=none",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=268435456,mode=1777",
        "--mount", f"type=bind,src={payload_dir},dst=/input,readonly",
        "--mount", f"type=bind,src={ROOT},dst=/harness,readonly",
        "--env=PYTHONDONTWRITEBYTECODE=1", "--env=OMP_NUM_THREADS=1",
        "--env=OPENBLAS_NUM_THREADS=1", "--env=MKL_NUM_THREADS=1",
        image_id, "python", "-I", "/harness/sandbox_entry.py",
    ]


def evaluate(candidate_code: str, private_record: dict[str, Any], image_id: str,
             *, test_timeout: float = 15, require_preflight: bool = True) -> dict[str, Any]:
    test_bytes = json.dumps(private_record["test_spec"], sort_keys=True, ensure_ascii=False,
                            separators=(",", ":")).encode()
    if hashlib.sha256(test_bytes).hexdigest() != private_record["test_spec_sha256"]:
        raise ValueError("test specification digest mismatch")
    environment = preflight(image_id) if require_preflight else {"image_id": image_id}
    name = "kv-functional-" + uuid.uuid4().hex
    payload = {"candidate_code": candidate_code, "entry_point": private_record["entry_point"],
               "test_spec": private_record["test_spec"], "test_timeout_seconds": test_timeout}
    with tempfile.TemporaryDirectory(prefix="kv-functional-input-") as temporary:
        directory = Path(temporary)
        directory.chmod(0o755)
        path = directory / "payload.json"
        path.write_text(json.dumps(payload, ensure_ascii=False))
        path.chmod(0o444)
        command = docker_command(image_id, directory, name, test_timeout)
        started = time.monotonic()
        try:
            completed = subprocess.run(command, capture_output=True, text=True,
                                       timeout=test_timeout + 20, check=False)
        except subprocess.TimeoutExpired:
            # Kill only the container created by this call, whose name carries a random UUID; other users' containers are never touched.
            try:
                subprocess.run(["docker", "kill", name], capture_output=True, timeout=10, check=False)
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.SubprocessError):
                raise SandboxUnavailable(f"container wall timeout; cleanup not confirmed for owned container {name}")
            raise SandboxUnavailable("container wall timeout; infrastructure result, not candidate failure")
        if completed.returncode != 0:
            raise SandboxUnavailable(f"sandbox infrastructure exited {completed.returncode}: {completed.stderr[-1000:]}")
        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise SandboxUnavailable("invalid sandbox result") from error
        if result.get("schema") != "functional-sandbox-result-v1" or result.get("status") not in {"pass", "fail", "timeout"}:
            raise SandboxUnavailable("unsupported sandbox result schema")
        result.update({"task_id": private_record["task_id"], "sandbox": environment,
                       "sandbox_wall_seconds": time.monotonic() - started,
                       "candidate_sha256": hashlib.sha256(candidate_code.encode()).hexdigest(),
                       "test_spec_sha256": private_record["test_spec_sha256"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--private-record", type=Path)
    parser.add_argument("--timeout", type=float, default=15)
    args = parser.parse_args()
    if args.preflight_only:
        print(json.dumps(preflight(args.image_id), ensure_ascii=False)); return
    if args.candidate is None or args.private_record is None:
        parser.error("--candidate and --private-record are required for execution")
    result = evaluate(args.candidate.read_text(), json.loads(args.private_record.read_text()),
                      args.image_id, test_timeout=args.timeout)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
