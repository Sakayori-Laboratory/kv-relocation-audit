#!/usr/bin/env python3
"""Check container execution, errors, timeouts, the read-only filesystem and the network ban with hand-written programs."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from prepare_data import canonical, digest, write_new
from sandbox import evaluate, preflight, docker_command

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("preserve prior safety receipt")
    environment = preflight(args.image_id)
    fixtures = {
        "pass": ("def candidate(): return 2", "assert candidate() == 2", "pass", 2),
        "failure": ("def candidate(): return 1", "assert candidate() == 2", "fail", 2),
        "exception": ("def candidate(): raise RuntimeError('fixture')", "candidate()", "fail", 2),
        "timeout": ("def candidate():\n    while True: pass", "candidate()", "timeout", 0.5),
        "isolation": ("def candidate():\n    return True", """import os, socket
assert os.getuid() == 65534
assert not os.path.exists('/root/.ssh')
assert not os.path.exists('/var/run/docker.sock')
try:
    with open('/etc/kv_write_probe', 'w') as f:
        f.write('forbidden')
except OSError:
    pass
else:
    raise AssertionError('root filesystem writable')
with socket.socket() as s:
    s.settimeout(0.3)
    assert s.connect_ex(('1.1.1.1', 443)) != 0
assert candidate()
""", "pass", 2),
    }
    rows = []
    for name, (code, test, expected, timeout) in fixtures.items():
        spec = {"mode": "python", "test_code": test, "test_setup": ""}
        private = {"task_id": "Safety/"+name, "entry_point": "candidate", "test_spec": spec,
                   "test_spec_sha256": digest(canonical(spec))}
        result = evaluate(code, private, args.image_id, test_timeout=timeout, require_preflight=False)
        rows.append({"name": name, "expected": expected, "result": result,
                     "control_passed": result["status"] == expected})
    command = docker_command(args.image_id, Path("/tmp/safety-placeholder"), "kv-functional-"+"a"*32, 2)
    receipt = {"schema": "functional-safety-controls-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "sandbox": environment, "controls": rows,
               "all_passed": all(r["control_passed"] for r in rows),
               "network_none_in_command": "--network=none" in command,
               "root_filesystem_readonly": "--read-only" in command,
               "host_execution_used": False, "model_forward_performed": False}
    write_new(args.output, canonical(receipt)+b"\n")
    print(json.dumps({"output": str(args.output), "all_passed": receipt["all_passed"]}))

if __name__ == "__main__":
    main()
