#!/usr/bin/env python3
"""Single-case child process inside the disposable CPU pod; it sets up a chroot, drops privileges and enables seccomp.

Started only by cpu_pod_sandbox.py; the host must never exec candidate code directly.
The outer pod is created and destroyed separately by the caller; this program does not touch the cloud account.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import ctypes.util
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

DENIED_SYSCALLS = (
    "socket", "socketpair", "connect", "bind", "listen", "accept", "accept4",
    "sendto", "sendmsg", "sendmmsg", "recvfrom", "recvmsg", "recvmmsg",
    "clone", "clone3", "fork", "vfork", "execve", "execveat",
    "ptrace", "process_vm_readv", "process_vm_writev", "kill", "tkill", "tgkill",
    "pidfd_open", "pidfd_getfd", "pidfd_send_signal",
    "mount", "umount2", "pivot_root", "chroot", "unshare", "setns",
    "open_tree", "move_mount", "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr",
    "setuid", "setgid", "setreuid", "setregid", "setresuid", "setresgid", "setgroups",
    "setfsuid", "setfsgid", "capset", "prctl", "seccomp",
    "bpf", "perf_event_open", "userfaultfd", "io_uring_setup", "io_uring_enter", "io_uring_register",
    "open_by_handle_at", "name_to_handle_at", "keyctl", "add_key", "request_key",
    "init_module", "finit_module", "delete_module", "kexec_load", "kexec_file_load",
    "reboot", "swapon", "swapoff", "mknod", "mknodat", "setrlimit", "prlimit64",
)
REQUIRED_DENIALS = {"socket", "connect", "clone", "execve", "ptrace", "mount", "chroot", "kill"}
# Default is EPERM; explicitly allow what single-process CPython/pytest needs, with file I/O inside the chroot.
# System calls that are not listed are denied automatically, so safety does not rely on the deny list above being complete.
ALLOWED_SYSCALLS = (
    "read", "write", "readv", "writev", "pread64", "pwrite64", "close", "close_range",
    "open", "openat", "openat2", "creat", "stat", "lstat", "fstat", "newfstatat", "statx",
    "access", "faccessat", "faccessat2", "lseek", "getdents", "getdents64", "readlink", "readlinkat",
    "getcwd", "chdir", "fchdir", "mkdir", "mkdirat", "rmdir", "unlink", "unlinkat",
    "rename", "renameat", "renameat2", "link", "linkat", "symlink", "symlinkat",
    "chmod", "fchmod", "fchmodat", "utime", "utimes", "futimesat", "utimensat",
    "truncate", "ftruncate", "fsync", "fdatasync", "flock", "fcntl", "ioctl",
    "dup", "dup2", "dup3", "pipe", "pipe2", "poll", "ppoll", "select", "pselect6",
    "epoll_create", "epoll_create1", "epoll_ctl", "epoll_wait", "epoll_pwait",
    "mmap", "mprotect", "munmap", "mremap", "madvise", "brk", "futex", "futex_waitv",
    "rt_sigaction", "rt_sigprocmask", "rt_sigreturn", "sigaltstack", "restart_syscall",
    "clock_gettime", "gettimeofday", "time", "nanosleep", "clock_nanosleep", "sched_yield", "sched_getaffinity",
    "getpid", "getppid", "gettid", "getuid", "geteuid", "getgid", "getegid", "getgroups", "getresuid", "getresgid",
    "uname", "sysinfo", "getrandom", "statfs", "fstatfs", "getrlimit", "getrusage", "times", "getcpu",
    "exit", "exit_group",
)


def load_seccomp():
    name = ctypes.util.find_library("seccomp")
    if not name:
        raise RuntimeError("libseccomp is required; refusing unrestricted execution")
    lib = ctypes.CDLL(name, use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add.restype = ctypes.c_int
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_load.restype = ctypes.c_int
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    return lib


def install_seccomp(lib):
    allow = 0x7FFF0000
    deny = 0x00050000 | errno.EPERM
    ctx = lib.seccomp_init(deny)
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    blocked, unavailable = [], []
    try:
        if set(ALLOWED_SYSCALLS).intersection(DENIED_SYSCALLS):
            raise RuntimeError("conflicting seccomp policy")
        for name in ALLOWED_SYSCALLS:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number < 0:
                unavailable.append(name)
                continue
            if lib.seccomp_rule_add(ctx, allow, number, 0) != 0:
                raise RuntimeError("cannot install seccomp rule: " + name)
        blocked = list(DENIED_SYSCALLS)
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("kernel refused seccomp; candidate was not executed")
    finally:
        lib.seccomp_release(ctx)
    return {"default_action": "EPERM", "allowed": list(ALLOWED_SYSCALLS),
            "explicitly_not_allowed": blocked, "unavailable_allow_names_on_architecture": unavailable}


def enter_jail(jail, timeout, runtime_paths, lib):
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError("worker setup requires root inside an authorized disposable Linux Pod")
    jail = Path(jail).resolve(strict=True)
    if jail == Path("/") or not (jail / ".kv-functional-jail").is_file():
        raise RuntimeError("invalid dedicated jail directory")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    os.setgroups([])
    os.chroot(jail)
    os.chdir("/input")
    resource.setrlimit(resource.RLIMIT_CPU, (max(1, math.ceil(timeout)), max(1, math.ceil(timeout))+1))
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16*1024**2, 16*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    os.setgid(65534)
    os.setuid(65534)
    if os.getuid() != 65534 or os.getgid() != 65534 or os.getgroups():
        raise RuntimeError("privilege drop failed")
    # PR_SET_DUMPABLE=4, PR_SET_NO_NEW_PRIVS=38.  After this, seccomp also forbids prctl.
    if libc.prctl(4, 0, 0, 0, 0) != 0 or libc.prctl(38, 1, 0, 0, 0) != 0:
        raise RuntimeError("prctl hardening failed")
    os.environ.clear()
    os.environ.update({"PATH": "/nonexistent", "HOME": "/tmp", "TMPDIR": "/tmp",
                       "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                       "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"})
    sys.path[:] = ["/input", "/input/python_testcases"] + runtime_paths
    sys.dont_write_bytecode = True
    # Keep no outer directory or file descriptor.  0/1/2 are the parent's pipes or dedicated log, with no sensitive content.
    os.closerange(3, 1048576)
    return install_seccomp(lib)


class PytestRecorder:
    def __init__(self):
        self.call_passes = 0
        self.skips = 0
        self.failures = 0
        self.collected = 0

    def pytest_collection_finish(self, session):
        self.collected = len(session.items)

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skips += 1
        if report.failed:
            self.failures += 1
        if report.when == "call" and report.passed:
            self.call_passes += 1


def execute_inside(payload, pytest_module):
    mode = payload["test_spec"]["mode"]
    timeout = float(payload["test_timeout_seconds"])
    expected_skips = int(payload["test_spec"].get("expected_author_skips", 0))
    result = {"status": "fail", "passed": False, "test_mode": mode,
              "exception": None, "test_count": None, "skipped_tests": 0,
              "expected_author_skips": expected_skips, "executed_tests": None}
    started = time.monotonic()
    with Path("/tmp/process.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            if mode == "python":
                namespace = {"__name__": "candidate"}
                exec(compile(Path("/input/candidate.py").read_text(), "candidate.py", "exec"), namespace)
                exec(compile(Path("/input/test.py").read_text(), "test.py", "exec"), namespace)
                result["passed"] = True
            elif mode == "quixbugs_pytest":
                recorder = PytestRecorder()
                code = pytest_module.main(["-q", "--capture=no", "--log-file=/tmp/pytest.log", "-p", "no:cacheprovider", "-p", "no:faulthandler",
                    "--rootdir=/input", "--confcutdir=/input",
                    "/input/python_testcases/test_"+payload["entry_point"]+".py"], plugins=[recorder])
                result.update(returncode=int(code), test_count=recorder.collected,
                              skipped_tests=recorder.skips, executed_tests=recorder.call_passes+recorder.failures)
                if int(code) in (3, 4, 5):
                    result["status"] = "infrastructure_error"
                result["passed"] = bool(code == 0 and recorder.call_passes > 0 and
                                         recorder.failures == 0 and recorder.skips == expected_skips)
            else:
                raise ValueError("unsupported test mode")
        except BaseException as exc:
            result["exception"] = type(exc).__name__
    if result["passed"]:
        result["status"] = "pass"
    result["test_seconds"] = time.monotonic()-started
    result["log_bytes"] = Path("/tmp/process.log").stat().st_size
    with Path("/tmp/process.log").open("rb") as handle:
        handle.seek(max(0, result["log_bytes"]-8192))
        result["log_tail"] = handle.read(8192).decode("utf-8", errors="replace")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jail", required=True, type=Path)
    parser.add_argument("--runtime-paths-json", required=True)
    args = parser.parse_args()
    if not os.environ.get("RUNPOD_POD_ID"):
        raise RuntimeError("missing outer disposable Runpod identity")
    payload = json.loads((args.jail/"input/payload.json").read_text())
    timeout = float(payload["test_timeout_seconds"])
    if not .1 <= timeout <= 120:
        raise ValueError("invalid timeout")
    # Load C extensions and pytest in the trusted phase, then forbid new processes and exec.
    import pytest
    lib = load_seccomp()
    policy = enter_jail(args.jail, timeout, json.loads(args.runtime_paths_json), lib)
    Path("/tmp/worker_ready.json").write_text(json.dumps({"uid":os.getuid(), "gid":os.getgid(), "pid":os.getpid(), "seccomp":policy}))
    result = execute_inside(payload, pytest)
    print(json.dumps({"schema": "functional-cpu-pod-result-v1", "seccomp": policy,
                      "uid": os.getuid(), "gid": os.getgid(), **result}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
