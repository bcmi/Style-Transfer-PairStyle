#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "${PYTHON_BIN:-python}" "$root/inference/infer_style_transfer_megastyle_v2.py" --help
fi
task=${1:?Usage: bash inference/run.sh style|makeup evaluation.json [inference flags]}
metadata=${2:?Pass an evaluation JSON in the PairStyle format}
shift 2
case "$task" in
    style|makeup) ;;
    *) echo "Unknown inference task: $task" >&2; exit 2 ;;
esac
models=${MODEL_ROOT:-$root/checkpoints}
python=${PYTHON_BIN:-python}
checkpoint_root=${CHECKPOINT_ROOT:-$root/checkpoints}
ckpt=${CHECKPOINT:-$checkpoint_root/pairstyle.safetensors}
[[ -s "$ckpt" ]] || { echo "Missing PairStyle checkpoint: $ckpt" >&2; exit 2; }
[[ -s "$metadata" ]] || { echo "Missing evaluation JSON: $metadata" >&2; exit 2; }
megastyle="$models/MegaStyle/megastyle_encoder.pth"
[[ -s "$megastyle" ]] || { echo "Missing MegaStyle encoder: $megastyle" >&2; exit 2; }
for folder in Qwen-Image-Edit-2511 siglip-so400m-patch14-384; do
    [[ -d "$models/$folder" ]] || { echo "Missing model directory: $models/$folder" >&2; exit 2; }
done
processes=${NUM_PROCESSES:-1}
launcher=(--num_processes "$processes" --num_machines 1 --mixed_precision bf16 --dynamo_backend no)
[[ "$processes" =~ ^[1-9][0-9]*$ ]] || { echo 'NUM_PROCESSES must be a positive integer' >&2; exit 2; }
if (( processes > 1 )); then
    launcher+=(--multi_gpu)
fi
exec "$python" -m accelerate.commands.launch "${launcher[@]}" \
    "$root/inference/infer_style_transfer_megastyle_v2.py" \
    --root "$models/Qwen-Image-Edit-2511" --ckpt "$ckpt" \
    --siglip_model_path "$models/siglip-so400m-patch14-384" \
    --megastyle_encoder_path "$megastyle" \
    --json_path "$metadata" --data_root "${DATA_ROOT:-$root/datasets}" \
    --output_path "${OUTPUT_DIR:-$root/runs/infer-$task}" "$@"
