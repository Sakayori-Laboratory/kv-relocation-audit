#!/usr/bin/env python3
"""Optional backend for a disposable Runpod CPU container; it must be approved and pass the isolation controls before use.

It rents and destroys no resources, reads no API key and connects to no other host.  The code runs only inside
the rented CPU pod; RUNPOD_POD_ID must not be forged to permit execution on a local machine.
"""
from __future__ import annotations
import argparse
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import selectors
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE/"cpu_pod_worker.py"

class SandboxUnavailable(RuntimeError):
    pass

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()

def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def require_pod():
    if sys.platform != "linux" or os.geteuid() != 0 or not os.environ.get("RUNPOD_POD_ID"):
        raise SandboxUnavailable("requires an authorized disposable Runpod Linux CPU container as root")
    if not ctypes.util.find_library("seccomp"):
        raise SandboxUnavailable("libseccomp missing; no unrestricted fallback")

def require_dedicated_root(root):
    root = Path(root).resolve()
    if root in {Path("/"), Path("/tmp"), Path("/root"), Path("/workspace"), HERE}:
        raise ValueError("use a new task-specific runtime directory")
    if not root.name.startswith("kv-functional-runtime-"):
        raise ValueError("runtime directory must use kv-functional-runtime- prefix")
    return root

def copy_runtime_file(source, destination):
    source = Path(source).resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    destination.chmod(0o444)

def prepare_runtime(root):
    require_pod()
    root = require_dedicated_root(root)
    if root.exists():
        raise FileExistsError("refuse to overwrite runtime")
    root.mkdir(parents=True, mode=0o700)
    base = root/"base"
    base.mkdir(mode=0o755)
    paths = sorted(set([sysconfig.get_path("stdlib"), sysconfig.get_path("purelib"),
                        sysconfig.get_path("platlib"), str(Path(sysconfig.get_path("stdlib"))/"lib-dynload")]))
    # Copy only the Python runtime of the clean container; never /root, /workspace, /proc or credentials.
    for path in paths:
        fixed_venv = "/opt/kv-functional-venv/lib/python3.12/site-packages"
        if not path.startswith(("/usr/local/lib/python", "/usr/lib/python")) and path != fixed_venv:
            raise SandboxUnavailable("unsupported Python installation path")
        source = Path(path)
        target = base/path.lstrip("/")
        if target.exists():
            continue
        shutil.copytree(source, target, symlinks=False,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Extension modules need shared libraries; enumerate them from the ldd output of the trusted Python and extensions instead of copying the whole system.
    binaries = [Path(sys.executable)] + list(Path(sysconfig.get_path("stdlib")).glob("lib-dynload/*.so"))
    libraries = set()
    for binary in binaries:
        output = subprocess.run(["ldd", str(binary)], text=True, capture_output=True, check=True, timeout=20).stdout
        for line in output.splitlines():
            match = re.search(r"(/[^\s()]+)", line)
            if match:
                libraries.add(match.group(1))
    for path in sorted(libraries):
        copy_runtime_file(path, base/path.lstrip("/"))
    for path in sorted(base.rglob("*"), reverse=True):
        if path.is_symlink():
            raise SandboxUnavailable("runtime preparation unexpectedly retained a symlink")
        path.chmod(0o555 if path.is_dir() else 0o444)
    (base/".kv-functional-jail").write_text("disposable-functional-case\n")
    (base/".kv-functional-jail").chmod(0o444)
    inventory = {str(p.relative_to(base)): hash_file(p) for p in sorted(base.rglob("*")) if p.is_file()}
    receipt = {"schema":"functional-cpu-runtime-v1", "pod_id":os.environ["RUNPOD_POD_ID"],
               "python":platform.python_version(),"runtime_paths":paths,
               "files":inventory,"worker_sha256":hash_file(WORKER),
               "network_policy":"seccomp-deny-network-syscalls", "persistent_volume_attached":False}
    # Whether a volume is attached is verified by whoever deploys the pod; environment variables are not treated as platform evidence here.
    receipt["persistent_volume_attached"] = "must_be_verified_by_deployment_receipt"
    receipt["fingerprint"] = hashlib.sha256(canonical(receipt)).hexdigest()
    with (root/"runtime.json").open("x") as f:
        json.dump(receipt,f,sort_keys=True)
    return receipt

def preflight(root):
    require_pod()
    root = require_dedicated_root(root)
    receipt = json.loads((root/"runtime.json").read_text())
    identity = dict(receipt)
    fingerprint = identity.pop("fingerprint")
    if hashlib.sha256(canonical(identity)).hexdigest() != fingerprint:
        raise SandboxUnavailable("runtime receipt corrupted")
    if receipt["pod_id"] != os.environ["RUNPOD_POD_ID"] or receipt["worker_sha256"] != hash_file(WORKER):
        raise SandboxUnavailable("runtime/worker identity mismatch")
    for relative, expected in receipt["files"].items():
        path = root/"base"/relative
        if not path.is_file() or path.is_symlink() or hash_file(path) != expected:
            raise SandboxUnavailable("runtime file changed: "+relative)
        if path.stat().st_uid != 0 or path.stat().st_mode & 0o222:
            raise SandboxUnavailable("runtime file not immutable for candidate UID")
    return {"backend":"disposable-cpu-pod-chroot-seccomp-v1", "runtime_fingerprint":fingerprint,
            "pod_id":receipt["pod_id"],"python":receipt["python"],"worker_sha256":receipt["worker_sha256"],
            "backend_sha256": hash_file(Path(__file__))}

def write_input(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o444)

def prepare_case(jail, payload):
    mode = payload["test_spec"]["mode"]
    entry = payload["entry_point"]
    if not re.fullmatch(r"[A-Za-z_]\w*", entry) or len(payload["candidate_code"].encode()) > 1024*1024:
        raise ValueError("invalid candidate")
    folder = jail/"input"
    spec = payload["test_spec"]
    write_input(folder/"payload.json", json.dumps(payload))
    if mode == "python":
        write_input(folder/"candidate.py", payload["candidate_code"])
        write_input(folder/"test.py", spec.get("test_setup", "")+"\n"+spec["test_code"])
    elif mode == "quixbugs_pytest":
        write_input(folder/"python_programs"/(entry+".py"),payload["candidate_code"])
        write_input(folder/"python_programs/__init__.py","")
        write_input(folder/"python_testcases"/("test_"+entry+".py"),spec["test_code"])
        write_input(folder/"python_testcases/load_testdata.py",spec["load_testdata_code"])
        write_input(folder/"json_testcases"/(entry+".json"),spec["json_testcases"])
        write_input(folder/"conftest.py",spec["conftest_code"])
    else:
        raise ValueError("unknown test mode")
    for directory in [folder]+[p for p in folder.rglob("*") if p.is_dir()]:
        directory.chmod(0o555)
    scratch = jail/"tmp"
    scratch.mkdir(mode=0o700)
    os.chown(scratch,65534,65534)

def evaluate(candidate_code, private_record, runtime_root, *, test_timeout=15, require_preflight=True):
    require_pod()
    if not .1 <= test_timeout <= 120:
        raise ValueError("invalid test timeout")
    root = require_dedicated_root(runtime_root)
    spec = private_record["test_spec"]
    if hashlib.sha256(canonical(spec)).hexdigest() != private_record["test_spec_sha256"]:
        raise ValueError("test digest mismatch")
    environment = preflight(root) if require_preflight else {"backend":"disposable-cpu-pod-chroot-seccomp-v1"}
    receipt = json.loads((root/"runtime.json").read_text())
    payload = {"candidate_code":candidate_code,"entry_point":private_record["entry_point"],
               "test_spec":spec,"test_timeout_seconds":test_timeout}
    cases = root/"cases"
    cases.mkdir(mode=0o700,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="case-",dir=cases) as temporary:
        jail = Path(temporary)/"jail"
        shutil.copytree(root/"base",jail,copy_function=os.link)
        prepare_case(jail,payload)
        command = [sys.executable,"-I",str(WORKER),"--jail",str(jail),
                   "--runtime-paths-json",json.dumps(receipt["runtime_paths"])]
        env = {"PATH":"/usr/local/bin:/usr/bin:/bin", "RUNPOD_POD_ID":os.environ["RUNPOD_POD_ID"],
               "PYTHONDONTWRITEBYTECODE":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1", "PYTHONHASHSEED":"0"}
        started = time.monotonic()
        process = subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,close_fds=True)
        buffers={"stdout":bytearray(),"stderr":bytearray()}
        selector=selectors.DefaultSelector()
        selector.register(process.stdout,selectors.EVENT_READ,"stdout")
        selector.register(process.stderr,selectors.EVENT_READ,"stderr")
        deadline=time.monotonic()+test_timeout+5
        timed_out=False
        try:
            while selector.get_map():
                if time.monotonic() >= deadline:
                    timed_out=True
                    break
                for key,_ in selector.select(min(.1,max(0,deadline-time.monotonic()))):
                    chunk=os.read(key.fileobj.fileno(),8192)
                    if not chunk:
                        selector.unregister(key.fileobj)
                    else:
                        buffers[key.data].extend(chunk)
                        if len(buffers[key.data]) > 256*1024:
                            raise SandboxUnavailable("worker output exceeded bounded pipe budget")
            if timed_out:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait(timeout=5)
                if not (jail/"tmp/worker_ready.json").is_file():
                    raise SandboxUnavailable("worker timed out before isolation-ready receipt")
                result = {"status":"timeout","passed":False,"exception":"WallClockTimeout"}
            else:
                process.wait(timeout=5)
                data=buffers["stdout"].decode(errors="replace")
                error=buffers["stderr"][-4096:].decode(errors="replace")
                if process.returncode in (-signal.SIGXCPU,-signal.SIGKILL,-signal.SIGXFSZ):
                    if not (jail/"tmp/worker_ready.json").is_file():
                        raise SandboxUnavailable("resource termination before isolation-ready receipt")
                    result={"status":"timeout","passed":False,"exception":"ResourceLimit"}
                elif process.returncode != 0:
                    raise SandboxUnavailable(f"worker failed before a trusted result ({process.returncode}): {error}")
                else:
                    try:
                        result=json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise SandboxUnavailable("invalid worker result") from exc
                    if result.get("schema") != "functional-cpu-pod-result-v1" or result.get("uid") != 65534:
                        raise SandboxUnavailable("unexpected worker result identity")
                    if result.get("status") == "infrastructure_error":
                        failed = root/"failures"
                        failed.mkdir(mode=0o700,exist_ok=True)
                        failure = {"task_id":private_record["task_id"], "result":result,
                                   "candidate_sha256":hashlib.sha256(candidate_code.encode()).hexdigest(),
                                   "test_spec_sha256":private_record["test_spec_sha256"], "sandbox":environment}
                        failure_path = failed/("infrastructure-"+str(time.time_ns())+".json")
                        with failure_path.open("x") as handle:
                            json.dump(failure,handle,sort_keys=True)
                        raise SandboxUnavailable("pytest infrastructure failure; preserved at "+str(failure_path)+": "+result.get("log_tail","")[-8192:])
        finally:
            selector.close()
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait(timeout=5)
            process.stdout.close()
            process.stderr.close()
        result.update(task_id=private_record["task_id"],sandbox=environment,
                      sandbox_wall_seconds=time.monotonic()-started,
                      candidate_sha256=hashlib.sha256(candidate_code.encode()).hexdigest(),
                      test_spec_sha256=private_record["test_spec_sha256"])
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","preflight"])
    parser.add_argument("--runtime-root",type=Path,required=True)
    args=parser.parse_args()
    result=prepare_runtime(args.runtime_root) if args.action=="prepare" else preflight(args.runtime_root)
    print(json.dumps({k:v for k,v in result.items() if k!="files"},sort_keys=True))

if __name__=="__main__":
    main()
