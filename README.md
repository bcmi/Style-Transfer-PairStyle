# PairStyle

**Pairwise-Guided Image Stylization with Dual-Path Pairwise Guidance**

[![arXiv](https://img.shields.io/badge/arXiv-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.35264)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-ffcc4d?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/bingjie/pairstyle_dataset/tree/main)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-Weights-2767b0?logo=huggingface&logoColor=white)](https://huggingface.co/bingjie/PairStyle/blob/main/pairstyle.safetensors)

PairStyle transfers the appearance change demonstrated by a before-and-after reference pair to a new image.

## Qualitative results

### PairStyle outputs

![Three PairStyle results for golden-hour lighting, comic-book architecture, and a monochrome ink treatment transferred from a snowy street scene to a dessert photograph. Each panel shows the reference edit above the query and PairStyle output.](assets/pairstyle-results.jpg)

### Makeup transfer examples

![Three makeup edits from left to right: vivid multicolor makeup, blue eyeshadow, and metallic gold face paint.](assets/pairstyle-makeup-gallery.jpg)

<!-- Source: metadata/makeup_v2_train.json, zero-based indices 261, 418, and 85. -->

### Source video examples

Six clips from the video collection illustrate changes in season, weather, and rendering style. Each panel aligns three original frames with their stylized counterparts. [Browse the source video archives](https://huggingface.co/datasets/bingjie/edited_videos/tree/main/ue_filter).

![Three aligned frame pairs for each of six edits: autumn foliage, winter snow, rain, mist, oil painting, and black-and-white comic rendering. Original frames are above the corresponding stylized frames.](assets/pairstyle-video-gallery.jpg)

<!-- Source clips in selected_v1.zip.
     AncientRuins_ep8_2025-11-17-21-57-50, clip_007.mp4 and clip_007/style_020.mp4.
     ModularNeighborhood_ep29_2025-11-23-14-05-30, clip_004.mp4 and clip_004/style_013.mp4.
     Colosseum_Desert_ep24_2025-11-16-03-50-00, clip_008.mp4 and clip_008/style_010.mp4.
     InteriorDemo_NEW_ep32_2025-11-17-20-39-17, clip_005.mp4 and clip_005/style_004.mp4.
     ModularNeighborhood_ep21_2025-11-23-13-29-11, clip_002.mp4 and clip_002/style_009.mp4.
     Source clip in selected_v1_ys.zip.
     ModularSciFiVillage_ep31_2025-11-23-17-34-14, clip_004.mp4 and clip_004/style_013.mp4.
-->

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

## Citation

If you use PairStyle in your research, please cite our paper.

```bibtex
@misc{gao2026pairstyle,
  title         = {Pairwise-Guided Image Stylization with Dual-Path Pairwise Guidance},
  author        = {Gao, Bingjie and Chang, Shuochen and Liu, Qingyang and Yang, Shuai and Guo, Fengjun and Niu, Li},
  year          = {2026},
  eprint        = {2612.35264},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35264}
}
```
