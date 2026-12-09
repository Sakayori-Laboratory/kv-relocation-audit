#!/usr/bin/env bash
# Generates on the pinned physical GPU 1 only; this script does not call Docker and runs no candidate Python code.
set -euo pipefail
readonly SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
readonly ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
readonly PYTHON="${KV_CONTROL_PYTHON:?set KV_CONTROL_PYTHON to the Python interpreter of the experiment environment}"
readonly GPU1_UUID="${KV_CONTROL_GPU_UUID:?set KV_CONTROL_GPU_UUID to the UUID of physical GPU 1}"
MANIFEST=""
MODEL_PATH=""
OUTPUT=""
CONTROLS_ONLY=false

while (($#)); do
  case "$1" in
    --manifest|--model-path|--output)
      (($# >= 2)) || { printf 'Missing value for %s\n' "$1" >&2; exit 64; }
      case "$1" in
        --manifest) MANIFEST="$2" ;;
        --model-path) MODEL_PATH="$2" ;;
        --output) OUTPUT="$2" ;;
      esac
      shift 2 ;;
    --controls-only) CONTROLS_ONLY=true; shift ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 64 ;;
  esac
done

[[ -n "${MANIFEST}" && -n "${MODEL_PATH}" && -n "${OUTPUT}" ]] || {
  printf 'Required: --manifest FILE --model-path DIRECTORY --output NEW_OR_RESUMABLE_DIRECTORY\n' >&2
  exit 64
}
cd "${ROOT}"
[[ -x "${PYTHON}" && -f "${MANIFEST}" && -d "${MODEL_PATH}" ]] || {
  printf 'Pinned Python, manifest or model directory unavailable.\n' >&2; exit 66;
}
[[ ! -f "${OUTPUT}/completion.json" ]] || {
  printf 'Completed output directory will not be overwritten.\n' >&2; exit 73;
}
if [[ -d "${OUTPUT}/failures" ]] && \
   find "${OUTPUT}/failures" -type f -name '*.json' -print -quit | grep -q .; then
  printf 'Failed output directory requires a new documented revision; refusing to resume.\n' >&2
  exit 73
fi

export CUDA_VISIBLE_DEVICES="${GPU1_UUID}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${OUTPUT}/launcher_logs"
readonly LOG="${OUTPUT}/launcher_logs/launch-$(date -u +%Y%m%dT%H%M%S)-$$.log"
(set -o noclobber; : > "${LOG}") || exit 73
exec > >(tee -a "${LOG}") 2>&1
trap 'run_status=$?; printf "%s Functional generator exit status: %s\n" "$(date -u +%FT%TZ)" "${run_status}"' EXIT
printf '%s Waiting for the project GPU1 lock; no GPU0 fallback.\n' "$(date -u +%FT%TZ)"
exec 9>/tmp/addressed_span_research_gpu_1.lock
flock -w 600 9 || { printf 'GPU1 project lock unavailable.\n' >&2; exit 73; }

# The manifest check and the GPU memory check both finish before the model is loaded; a failure exits immediately.
"${PYTHON}" -c 'import sys; sys.path.insert(0,"experiments/rebuttal_20261101/functional"); from gpu_run import validate_manifest,file_hash; m=validate_manifest(sys.argv[1]); print({"protocol_id":m["protocol_id"],"fingerprint":m["fingerprint"],"manifest_sha256":file_hash(sys.argv[1]),"launcher_sha256":file_hash(sys.argv[2]),"cases":len(m["cases"]),"timing_claims":False})' \
  "${MANIFEST}" "${SCRIPT_PATH}"
"${PYTHON}" -c 'import sys; sys.path.insert(0,"experiments/rebuttal_20261101"); from gpu_quality_guard import snapshot; print(snapshot(allow_self=True))'

run_args=(--manifest "${MANIFEST}" --model-path "${MODEL_PATH}" --output "${OUTPUT}")
if "${CONTROLS_ONLY}"; then
  run_args+=(--controls-only)
fi
printf '%s Starting quality-only functional generation on physical GPU1.\n' "$(date -u +%FT%TZ)"
"${PYTHON}" experiments/rebuttal_20261101/functional/gpu_run.py "${run_args[@]}"
printf '%s Functional generation completed; functional testing is a separate authorized CPU step.\n' "$(date -u +%FT%TZ)"
