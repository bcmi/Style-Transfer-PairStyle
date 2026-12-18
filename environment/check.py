import argparse
import platform
import sys

import torch
from transformers import AutoProcessor, Qwen2VLProcessor, SiglipVisionModel

from diffsynth.pipelines.qwen_image import QwenImagePipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    assert AutoProcessor and Qwen2VLProcessor and SiglipVisionModel and QwenImagePipeline
    device = 'cuda' if args.cuda else 'cpu'
    if args.cuda:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit('A CUDA GPU with BF16 support is required.')
        print('GPU', torch.cuda.get_device_name())
    x = torch.ones((8, 8), device=device, dtype=torch.bfloat16)
    assert (x @ x).sum().item() == 512
    print(f'Python {sys.version.split()[0]}, {platform.platform()}')
    print(f'PyTorch {torch.__version__}, CUDA runtime {torch.version.cuda}, {device} BF16 check passed')


if __name__ == '__main__':
    main()
