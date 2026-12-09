#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
  printf 'usage: %s COMMAND [ARG ...]\n' "$0" >&2
  exit 2
fi

readonly PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly GPU_INDEX="${DNR_GPU_INDEX:-1}"
readonly MAX_USED_MIB="${DNR_MAX_PREEXISTING_MIB:-256}"
readonly MAX_UTIL_PERCENT="${DNR_MAX_PREEXISTING_UTIL:-5}"
readonly LOCK_PATH="/tmp/addressed_span_research_gpu_${GPU_INDEX}.lock"

exec 9>"${LOCK_PATH}"
if ! flock -n 9; then
  printf 'GPU %s is already reserved by another addressed-span process.\n' "${GPU_INDEX}" >&2
  exit 73
fi

# Consume the complete nvidia-smi stream.  Exiting awk after the first row makes
# nvidia-smi receive SIGPIPE for GPU 0 under `set -o pipefail`, which incorrectly
# turns a successful preflight into exit 141 on multi-GPU hosts.
gpu_row="$({ nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits; } | awk -F', *' -v idx="${GPU_INDEX}" '$1 == idx {print}')"
if [[ -z "${gpu_row}" ]]; then
  printf 'GPU index %s was not found.\n' "${GPU_INDEX}" >&2
  exit 74
fi

IFS=',' read -r observed_index gpu_uuid gpu_name used_mib util_percent temperature <<<"${gpu_row}"
used_mib="${used_mib//[[:space:]]/}"
util_percent="${util_percent//[[:space:]]/}"
gpu_uuid="${gpu_uuid//[[:space:]]/}"

process_count="$({ nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits 2>/dev/null || true; } | awk -v uuid="${gpu_uuid}" '$1 == uuid {count++} END {print count+0}')"
if (( process_count > 0 || used_mib > MAX_USED_MIB || util_percent > MAX_UTIL_PERCENT )); then
  printf 'Refusing GPU %s: processes=%s, used=%s MiB, utilization=%s%%.\n' \
    "${GPU_INDEX}" "${process_count}" "${used_mib}" "${util_percent}" >&2
  exit 75
fi

mkdir -p "${PROJECT_ROOT}/results/environment/remote/preflight"
readonly TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
readonly PREFLIGHT_PATH="${PROJECT_ROOT}/results/environment/remote/preflight/${TIMESTAMP}_gpu${GPU_INDEX}.txt"
{
  date -u +'%Y-%m-%dT%H:%M:%SZ'
  printf 'selected_physical_gpu=%s\n' "${GPU_INDEX}"
  printf 'gpu_row=%s\n' "${gpu_row}"
  printf 'preexisting_compute_process_count=%s\n' "${process_count}"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
} > "${PREFLIGHT_PATH}"

export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
printf 'GPU preflight passed; physical GPU %s is exposed to the command as cuda:0.\n' "${GPU_INDEX}"
exec "$@"
