import os

from safetensors import safe_open
import torch
from torch import nn


def checkpoint_uses_pair_encoding(checkpoint):
    with safe_open(checkpoint, framework="pt", device="cpu") as tensors:
        return any(name.endswith((".role_embeddings.weight", ".global_proj.weight", ".global_proj.bias"))
                   for name in tensors.keys())


def cross_attention_blocks(num_blocks, stride, paper_conditioning):
    if stride < 1:
        raise ValueError("Cross-attention interval must be positive")
    first_block = stride - 1 if paper_conditioning else 0
    return {first_block + index * stride: index for index in range(num_blocks // stride)}


class StyleEncoder(nn.Module):
    def __init__(self, siglip_hidden_size=1152, dit_dim=3072, siglip_model_path=None,
                 megastyle_encoder_path=None, paper_conditioning=False):
        super().__init__()
        self.siglip_hidden_size = siglip_hidden_size

        from transformers import AutoProcessor, SiglipVisionModel

        self.vision_model = SiglipVisionModel.from_pretrained(siglip_model_path)
        self.processor = AutoProcessor.from_pretrained(siglip_model_path)
        print(f"[StyleEncoder] Loaded SigLIP SO400M from {siglip_model_path}")

        if megastyle_encoder_path is not None and os.path.isfile(megastyle_encoder_path):
            megastyle_ckpt = torch.load(megastyle_encoder_path, map_location="cpu")
            megastyle_state = (
                megastyle_ckpt["model"]
                if isinstance(megastyle_ckpt, dict) and "model" in megastyle_ckpt
                else megastyle_ckpt
            )
            msg = self.vision_model.load_state_dict(megastyle_state, strict=False)
            print(f"[StyleEncoder] MegaStyle encoder load_state_dict msg: {msg}")

        self.vision_model.eval()
        self.vision_model.requires_grad_(False)

        self.style_proj = nn.Linear(siglip_hidden_size, dit_dim)
        self.pair_encoding = None
        if paper_conditioning:
            self.pair_encoding = nn.ModuleDict({
                "role_embeddings": nn.Embedding(3, siglip_hidden_size),
                "global_proj": nn.Linear(2 * siglip_hidden_size, siglip_hidden_size),
            })
            with torch.no_grad():
                self.pair_encoding["role_embeddings"].weight.zero_()
                global_proj = self.pair_encoding["global_proj"]
                mean_weight = torch.eye(siglip_hidden_size, device=global_proj.weight.device) * 0.5
                global_proj.weight.copy_(torch.cat([mean_weight, mean_weight], dim=1))
                global_proj.bias.zero_()

    def _encode_single(self, image, device, dtype):
        inputs = self.processor(images=[image], return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)

        with torch.no_grad():
            outputs = self.vision_model(pixel_values=pixel_values)
            features = outputs.last_hidden_state
            global_feat = outputs.pooler_output
            global_feat = global_feat / global_feat.norm(p=2, dim=-1, keepdim=True)
        return features, global_feat

    def forward(self, style_images, device, dtype):
        if not isinstance(style_images, (list, tuple)):
            style_images = [style_images]

        all_features = []
        all_globals = []
        for image in style_images:
            features, pooled = self._encode_single(image, device, dtype)
            all_features.append(features)
            all_globals.append(pooled)

        if self.pair_encoding is None:
            style_global = torch.cat(all_globals, dim=0).mean(dim=0, keepdim=True)
        else:
            roles = self.pair_encoding["role_embeddings"].weight
            if len(all_features) == 2:
                all_features = [features + role for features, role in zip(all_features, roles[:2])]
                style_global = self.pair_encoding["global_proj"](torch.cat(all_globals, dim=-1))
            elif len(all_features) == 1:
                all_features[0] = all_features[0] + roles[2]
                style_global = all_globals[0]
            else:
                raise ValueError("Expected an ordered reference pair or one query image")

        style_tokens = self.style_proj(torch.cat(all_features, dim=1).to(dtype))
        return style_tokens, style_global
