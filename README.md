# PairStyle

PairStyle transfers the appearance change demonstrated by a before-and-after reference pair to a new image.

## Environment

Use Python 3.10 on Linux with a CUDA GPU that supports BF16.

```bash
PYTHON_BASE=python3.10 bash environment/setup.sh cuda
source .venv-cuda/bin/activate
export PYTHON_BIN="$PWD/.venv-cuda/bin/python"
export MODEL_ROOT=/path/to/base-models
export CHECKPOINT_ROOT=/path/to/pairstyle-weights
```

Use `bash environment/setup.sh cpu` to check CLI commands and data locally.

## Model Download

- PairStyle weights on [Hugging Face](https://huggingface.co/bingjie/PairStyle/resolve/main/pairstyle.safetensors) and [Baidu Netdisk](https://pan.baidu.com/s/1Mhgj8nA5ugCgsjuEB_rsjg?pwd=ysmh) (access code `ysmh`)
- [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)
- [SigLIP SO400M Patch14 384](https://huggingface.co/google/siglip-so400m-patch14-384/tree/9fdffc58afc957d1a03a25b10dba0329ab15c2a3)
- [MegaStyle encoder](https://huggingface.co/Gaojunyao/MegaStyle/blob/8ac053fb78602495e3a932789ccc6f5edbed943e/megastyle_encoder.pth)

Save `pairstyle.safetensors` to `$CHECKPOINT_ROOT/pairstyle.safetensors`.

```bash
hf download Qwen/Qwen-Image-Edit-2511 \
  --revision 6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 \
  --local-dir "$MODEL_ROOT/Qwen-Image-Edit-2511"
hf download google/siglip-so400m-patch14-384 \
  --revision 9fdffc58afc957d1a03a25b10dba0329ab15c2a3 \
  --local-dir "$MODEL_ROOT/siglip-so400m-patch14-384"
hf download Gaojunyao/MegaStyle megastyle_encoder.pth \
  --revision 8ac053fb78602495e3a932789ccc6f5edbed943e \
  --local-dir "$MODEL_ROOT/MegaStyle"
```

To download the PairStyle checkpoint from Hugging Face, run:

```bash
hf download bingjie/PairStyle pairstyle.safetensors --local-dir "$CHECKPOINT_ROOT"
```

## Training

Download the PairStyle dataset from [Hugging Face](https://huggingface.co/datasets/bingjie/pairstyle_dataset/tree/main) or [Baidu Netdisk](https://pan.baidu.com/s/1sKP7fU6ER4hbthVAmuJAUQ?pwd=anpd) (access code `anpd`).

```bash
export DATA_ROOT=/path/to/pairstyle-dataset
```

If you download the files manually, put the image archives in `$DATA_ROOT/archives/` and the two training manifests in `$DATA_ROOT/metadata/`.

For Hugging Face downloads, use `hf auth login` if authentication is required, then run:

```bash
hf download bingjie/pairstyle_dataset --repo-type dataset \
  --revision b72b7de91ea4327b8d62886303f6dbd9b302a8b5 \
  --include 'archives/images-*.tar.gz' 'metadata/style_train.json' 'metadata/makeup_v2_train.json' \
  --local-dir "$DATA_ROOT"
```

Extract all image archives into the same data root and validate the dataset.

```bash
for archive in "$DATA_ROOT"/archives/images-*.tar.gz; do
  tar -xzf "$archive" -C "$DATA_ROOT" || exit 1
done

"$PYTHON_BIN" datasets/validate.py --root "$DATA_ROOT"
```

```bash
export TORCHRUN_ARGS='--standalone --nproc-per-node=16'
OUTPUT_DIR="$PWD/runs/train-style" bash training/train.sh style

RESUME_CHECKPOINT="$PWD/runs/train-style/epoch-9.safetensors" \
  OUTPUT_DIR="$PWD/runs/train-makeup" bash training/train.sh makeup
```

Select the process count and rendezvous settings for your cluster. Set `RESUME_CHECKPOINT` to initialize the trainable modules from a compatible checkpoint, including the released weights. See the [training manifest format](datasets/README.md) for custom data.

## Inference

Provide a JSON array with three image paths in each row. The paths are relative to `DATA_ROOT`. Supply `image` to add a ground-truth image to the result panel.

```json
[
  {
    "edit_image": ["reference_before.png", "reference_after.png", "query.png"],
    "prompt": "Edit image 3 based on the transformation from image 1 to image 2."
  }
]
```

```bash
DATA_ROOT=/path/to/images OUTPUT_DIR="$PWD/runs/infer" \
  bash inference/run.sh style /path/to/inputs.json
```

Use `makeup` for makeup transfer. Set `CHECKPOINT` to select a compatible checkpoint.
