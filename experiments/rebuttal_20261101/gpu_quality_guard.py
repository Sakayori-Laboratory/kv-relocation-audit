"""GPU1 quality-only sharing guard; never permits or terminates other tasks."""
import os
import subprocess
from datetime import datetime, timezone

GPU_UUID = os.environ.get("KV_CONTROL_GPU_UUID", "")  # UUID of physical GPU 1 on the host
ALLOWED_PID = int(os.environ.get("KV_CONTROL_BACKGROUND_PID", "0"))  # one tolerated background process
ALLOWED_PROCESS = os.environ.get("KV_CONTROL_BACKGROUND_PROCESS", "")
MAX_BACKGROUND_MIB = 2048


def snapshot(*, allow_self=True):
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    row = next((r for r in rows if r.split(",")[0].strip() == "1"), None)
    if row is None or row.split(",")[1].strip() != GPU_UUID:
        raise RuntimeError("Expected physical GPU1 UUID is unavailable")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    selected = [r for r in processes if r.split(",")[0].strip() == GPU_UUID]
    background, unexpected = [], []
    for r in selected:
        fields = [v.strip() for v in r.split(",")]
        pid = int(fields[1])
        if allow_self and pid == os.getpid():
            continue
        if pid == ALLOWED_PID and fields[2] == ALLOWED_PROCESS and float(fields[3]) <= MAX_BACKGROUND_MIB:
            background.append(r)
        else:
            unexpected.append(r)
    if unexpected:
        raise RuntimeError(f"GPU1 unexpected process or expanded background workload: {unexpected}")
    fields = [v.strip() for v in row.split(",")]
    own_present = any(int(r.split(",")[1]) == os.getpid() for r in selected)
    if not own_present and (float(fields[3]) - float(fields[4]) < 32768 or float(fields[5]) > 10):
        raise RuntimeError("GPU1 initial free memory/utilization is unsuitable")
    return {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "gpu": row, "processes": selected,
            "authorized_background_processes": background,
            "unexpected_processes": unexpected,
            "quality_only": True, "exclusive_gpu": not background,
            "policy": "preforward-amendment-001; fixed PID/name; <=2048 MiB"}
