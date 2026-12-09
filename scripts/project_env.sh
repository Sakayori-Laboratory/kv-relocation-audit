#!/usr/bin/env bash
# Source this file from the repository root or any subdirectory:
#   source scripts/project_env.sh

if [[ -n "${BASH_SOURCE[0]-}" ]]; then
  _kv_audit_source="${BASH_SOURCE[0]}"
elif [[ -n "${ZSH_VERSION-}" ]]; then
  eval '_kv_audit_source=${(%):-%N}'
else
  _kv_audit_source="$0"
fi

_kv_audit_script_dir="$(cd "$(dirname "${_kv_audit_source}")" && pwd)"
_kv_audit_default_root="$(cd "${_kv_audit_script_dir}/.." && pwd)"

export KV_AUDIT_ROOT="${KV_AUDIT_ROOT:-${_kv_audit_default_root}}"
export KV_AUDIT_ARTIFACT_ROOT="${KV_AUDIT_ARTIFACT_ROOT:-${KV_AUDIT_ROOT}/artifacts}"
export KV_AUDIT_MODEL_ROOT="${KV_AUDIT_MODEL_ROOT:-${KV_AUDIT_ARTIFACT_ROOT}/models}"
export KV_AUDIT_DATA_ROOT="${KV_AUDIT_DATA_ROOT:-${KV_AUDIT_ARTIFACT_ROOT}/data}"
export KV_AUDIT_CACHE_ROOT="${KV_AUDIT_CACHE_ROOT:-${KV_AUDIT_ARTIFACT_ROOT}/cache}"
export HF_HOME="${HF_HOME:-${KV_AUDIT_CACHE_ROOT}/huggingface}"

mkdir -p \
  "${KV_AUDIT_ARTIFACT_ROOT}" \
  "${KV_AUDIT_MODEL_ROOT}" \
  "${KV_AUDIT_DATA_ROOT}" \
  "${KV_AUDIT_CACHE_ROOT}" \
  "${HF_HOME}"

unset _kv_audit_source _kv_audit_script_dir _kv_audit_default_root

