#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
profile=${1:?Usage: bash environment/setup.sh cuda|cpu}
base=${PYTHON_BASE:-python3.10}
venv=${ENV_DIR:-$root/.venv-$profile}
case "$profile" in
    cuda)
        [[ $(uname -s) == Linux ]] || { echo 'CUDA installation needs a Linux GPU host' >&2; exit 2; }
        nvidia-smi
        index=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}
        opts=(--index-url "$index")
        check=(--cuda)
        ;;
    cpu)
        opts=()
        check=()
        if [[ $(uname -s) == Linux ]]; then
            opts=(--index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}")
        fi
        ;;
    *) echo "Unknown environment profile: $profile" >&2; exit 2 ;;
esac
"$base" -m venv "$venv"
python="$venv/bin/python"
"$python" -m pip install --upgrade pip setuptools wheel
"$python" -m pip install ${opts[@]+"${opts[@]}"} 'torch==2.8.0' 'torchvision==0.23.0'
"$python" -m pip install -r "$root/requirements.txt"
"$python" -m pip install --no-build-isolation --no-deps -e "$root"
"$python" -m pip check
"$python" "$root/environment/check.py" ${check[@]+"${check[@]}"} | tee "$venv/check.txt"
"$python" -m pip freeze > "$venv/python-freeze.txt"
