#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/bootstrap_portable.sh [analysis|cpu|gpu-cu130] [venv-path]

analysis   Install validators, plotting, and paper-analysis dependencies.
cpu        Install the model stack with CPU PyTorch.
gpu-cu130  Install the frozen CUDA 13.0 model stack.
EOF
}

mode="${1:-analysis}"
venv_path="${2:-.venv}"
python_bin="${PYTHON_BIN:-python3}"

case "${mode}" in
  analysis|cpu|gpu-cu130) ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
cd "${repo_root}"

"${python_bin}" - <<'PY'
import sys
if not ((3, 12) <= sys.version_info[:2] < (3, 14)):
    raise SystemExit(
        "The frozen portable environment requires Python 3.12 or 3.13; "
        f"received {sys.version.split()[0]}. Set PYTHON_BIN explicitly."
    )
PY
"${python_bin}" -m venv "${venv_path}"
# shellcheck disable=SC1091
source "${venv_path}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements/analysis.txt

if [[ "${mode}" == "cpu" ]]; then
  python -m pip install -r requirements/torch-cpu.txt
  python -m pip install -r requirements/experiment.txt
elif [[ "${mode}" == "gpu-cu130" ]]; then
  python -m pip install -r requirements/torch-cu130.txt
  python -m pip install -r requirements/experiment.txt
fi

python -m pip install --no-deps -e .
python -m pip check
python scripts/check_portability.py

printf 'Environment ready: %s (%s)\n' "$(cd "${venv_path}" && pwd)" "${mode}"
