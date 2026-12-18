#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "${PYTHON_BIN:-python}" "$root/training/train_style_transfer_megastyle_v2_multijson.py" --help
fi
task=${1:?Usage: bash training/train.sh style|makeup [training flags]}
shift
data=${DATA_ROOT:-$root/datasets}
models=${MODEL_ROOT:-$root/checkpoints}
export DELTAEDIT_CKPTS_DIR="$models"
python=${PYTHON_BIN:-python}
case "$task" in
    style) files=(style_train.json) ;;
    makeup) files=(makeup_v2_train.json) ;;
    *) echo "Unknown training task: $task" >&2; exit 2 ;;
esac
ratios=1.0
if [[ -n ${TRAIN_MANIFESTS:-} ]]; then
    IFS=, read -r -a files <<< "$TRAIN_MANIFESTS"
    ratios=${TRAIN_RATIOS:?Provide one sampling ratio per training manifest}
fi
paths=()
for name in "${files[@]}"; do
    path="$data/metadata/$name"
    [[ -s "$path" ]] || { echo "Missing required training manifest: $path" >&2; exit 2; }
    paths+=("$path")
done
resume_args=()
if [[ -n ${RESUME_CHECKPOINT:-} ]]; then
    [[ -s "$RESUME_CHECKPOINT" ]] || { echo "Missing or empty resume checkpoint: $RESUME_CHECKPOINT" >&2; exit 2; }
    resume_args=(--resume_checkpoint "$RESUME_CHECKPOINT")
fi
megastyle="$models/MegaStyle/megastyle_encoder.pth"
[[ -s "$megastyle" ]] || { echo "Missing MegaStyle encoder: $megastyle" >&2; exit 2; }
for folder in Qwen-Image-Edit-2511 siglip-so400m-patch14-384; do
    [[ -d "$models/$folder" ]] || { echo "Missing model directory: $models/$folder" >&2; exit 2; }
done
metadata=$(IFS=,; echo "${paths[*]}")
read -r -a launcher <<< "${TORCHRUN_ARGS:---standalone --nproc-per-node=1}"
export TOKENIZERS_PARALLELISM=false
exec "$python" -m torch.distributed.run "${launcher[@]}" \
    "$root/training/train_style_transfer_megastyle_v2_multijson.py" \
    --dataset_base_path "$data" --data_file_keys image,edit_image --extra_inputs edit_image \
    --max_pixels 1048576 --dataset_repeat 1 --learning_rate 5e-5 --num_epochs 10 \
    --output_path "${OUTPUT_DIR:-$root/runs/train-$task}" \
    --lora_target_modules to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1 \
    --lora_rank 64 --use_gradient_checkpointing --dataset_num_workers 8 \
    --gradient_accumulation_steps 4 --find_unused_parameters --zero_cond_t \
    --siglip_model_path "$models/siglip-so400m-patch14-384" \
    --megastyle_encoder_path "$megastyle" \
    --siglip_hidden_size 1152 --tokenizer_path "$models/Qwen-Image-Edit-2511/tokenizer" \
    --processor_path "$models/Qwen-Image-Edit-2511/processor" --injection_mode both \
    --crossattn_inner_dim 1152 --crossattn_num_heads 8 --crossattn_every_n_layers 4 \
    --adaln_hidden_dim 512 --style_loss_weight 0.0 ${resume_args[@]+"${resume_args[@]}"} \
    --multi_dataset_paths "$metadata" --multi_dataset_ratios "$ratios" --multi_dataset_seed 42 "$@"
