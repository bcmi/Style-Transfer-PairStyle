
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import prod
from einops import rearrange
from PIL import Image, PngImagePlugin

from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from diffsynth.core import gradient_checkpoint_forward
from diffsynth.core.loader.file import load_adapter_checkpoint
from diffsynth.models.pairstyle_encoder import StyleEncoder, checkpoint_uses_pair_encoding, cross_attention_blocks


PANEL_REQUEST_KEY = "PairStyle request"


def _sorted_glob(pattern):
    paths = glob.glob(pattern)
    paths.sort()
    if not paths:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return paths






class LoRALayer(nn.Module):
    def __init__(self, original_layer: nn.Linear, rank=64, alpha=128):
        super().__init__()
        self.original_layer = original_layer.requires_grad_(False)
        self.rank = rank
        w = original_layer.weight
        dtype, device = w.dtype, w.device
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        self.register_buffer("scale", torch.tensor(alpha / rank, dtype=dtype, device=device))
        self.lora_A = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.original_layer(x) + self.lora_B(self.lora_A(x)) * self.scale


class StyleCrossAttentionLayer(nn.Module):
    def __init__(self, dim=3072, inner_dim=1152, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.q_proj = nn.Linear(dim, inner_dim)
        self.k_proj = nn.Linear(dim, inner_dim)
        self.v_proj = nn.Linear(dim, inner_dim)
        self.out_proj = nn.Linear(inner_dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, image, style_kv):
        B, N, _ = image.shape
        M = style_kv.shape[1]
        h, d = self.num_heads, self.head_dim
        q = self.q_proj(image).reshape(B, N, h, d).permute(0, 2, 1, 3)
        k = self.k_proj(style_kv).reshape(B, M, h, d).permute(0, 2, 1, 3)
        v = self.v_proj(style_kv).reshape(B, M, h, d).permute(0, 2, 1, 3)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(B, N, -1)
        return image + torch.tanh(self.scale) * self.out_proj(attn_out)


class StyleFiLMModulator(nn.Module):

    def __init__(self, style_dim=2304, dit_dim=3072, num_layers=60, hidden_dim=512):
        super().__init__()
        self.num_layers = num_layers
        self.backbone = nn.Sequential(
            nn.Linear(style_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.layer_heads = nn.ModuleList()
        for _ in range(num_layers):
            head = nn.Linear(hidden_dim, 2 * dit_dim)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.layer_heads.append(head)

    def forward(self, style_global):
        h = self.backbone(style_global)
        results = []
        for head in self.layer_heads:
            out = head(h)
            shift, scale = out.chunk(2, dim=-1)
            results.append((shift, scale))
        return results






def inject_lora_layers(model, lora_target_modules, rank, alpha):
    target_modules_list = [m.strip() for m in lora_target_modules.split(",") if m.strip()]
    to_replace = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(name.endswith(target) for target in target_modules_list):
            if "." in name:
                parent_name, child_name = name.rsplit(".", 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                child_name = name
            to_replace.append((parent, child_name, module))

    for parent, child_name, linear in to_replace:
        setattr(parent, child_name, LoRALayer(original_layer=linear, rank=rank, alpha=alpha))
    print(f"[StyleTransfer-v2] Replaced {len(to_replace)} Linear layers with LoRALayer.")


def load_style_transfer_checkpoint(
    ckpt_path, style_proj, lora_layers,
    crossattn_layers=None, film_modulator=None, allow_partial=False, pair_encoding=None,
):
    saveable = [style_proj, *lora_layers]
    if crossattn_layers is not None:
        saveable.extend(list(crossattn_layers))
    if film_modulator is not None:
        saveable.append(film_modulator)
    if pair_encoding is not None:
        saveable.append(pair_encoding)
    loaded = load_adapter_checkpoint(nn.ModuleList(saveable), ckpt_path, allow_partial=allow_partial)
    print(f"[StyleTransfer-v2] Loaded {loaded} trainable weights from {ckpt_path}")






def make_style_model_fn(
    pipe, style_cross_attn_layers, crossattn_block_map,
    style_film, style_tokens, style_global,
    input_tokens=None, input_global=None,
):
    def model_fn_with_style(**kwargs):
        dit = pipe.dit
        latents = kwargs["latents"]
        timestep = kwargs["timestep"]
        prompt_emb = kwargs["prompt_emb"]
        prompt_emb_mask = kwargs["prompt_emb_mask"]
        height = kwargs["height"]
        width = kwargs["width"]
        zero_cond_t = kwargs.get("zero_cond_t", False)
        enable_fp8_attention = kwargs.get("enable_fp8_attention", False)
        edit_latents = kwargs.get("edit_latents", None)
        layer_input_latents = kwargs.get("layer_input_latents", None)
        context_latents = kwargs.get("context_latents", None)
        layer_num = kwargs.get("layer_num", None)

        if layer_num is None:
            ln = 1
            img_shapes = [(1, latents.shape[2] // 2, latents.shape[3] // 2)]
        else:
            ln = layer_num + 1
            img_shapes = [(1, latents.shape[2] // 2, latents.shape[3] // 2)] * ln

        txt_seq_lens = prompt_emb_mask.sum(dim=1).tolist()
        ts = timestep / 1000

        image = rearrange(
            latents, "(B N) C (H P) (W Q) -> B (N H W) (C P Q)",
            H=height // 16, W=width // 16, P=2, Q=2, N=ln,
        )
        image_seq_len = image.shape[1]

        if context_latents is not None:
            img_shapes += [(context_latents.shape[0], context_latents.shape[2] // 2, context_latents.shape[3] // 2)]
            context_image = rearrange(
                context_latents, "B C (H P) (W Q) -> B (H W) (C P Q)",
                H=context_latents.shape[2] // 2, W=context_latents.shape[3] // 2, P=2, Q=2,
            )
            image = torch.cat([image, context_image], dim=1)

        if edit_latents is not None:
            edit_latents_list = edit_latents if isinstance(edit_latents, list) else [edit_latents]
            img_shapes += [(e.shape[0], e.shape[2] // 2, e.shape[3] // 2) for e in edit_latents_list]
            edit_image = [
                rearrange(e, "B C (H P) (W Q) -> B (H W) (C P Q)", H=e.shape[2] // 2, W=e.shape[3] // 2, P=2, Q=2)
                for e in edit_latents_list
            ]
            image = torch.cat([image] + edit_image, dim=1)

        if layer_input_latents is not None:
            img_shapes += [(layer_input_latents.shape[0], layer_input_latents.shape[2] // 2, layer_input_latents.shape[3] // 2)]
            layer_input_latents_flat = rearrange(layer_input_latents, "B C (H P) (W Q) -> B (H W) (C P Q)", P=2, Q=2)
            image = torch.cat([image, layer_input_latents_flat], dim=1)

        image = dit.img_in(image)

        style_tok = style_tokens.to(device=image.device, dtype=image.dtype)
        image = torch.cat([image, style_tok], dim=1)
        style_seq_len = style_tok.shape[1]

        if zero_cond_t:
            ts = torch.cat([ts, ts * 0], dim=0)
            modulate_index = torch.tensor(
                [[0] * prod(img_shapes[0]) + [1] * (sum([prod(s) for s in img_shapes[1:]]) + style_seq_len)],
                device=ts.device, dtype=torch.int,
            )
        else:
            modulate_index = None

        conditioning = dit.time_text_embed(
            ts, image.dtype,
            addition_t_cond=None if not dit.time_text_embed.use_additional_t_cond
            else torch.tensor([0]).to(device=image.device, dtype=torch.long),
        )

        text = dit.txt_in(dit.txt_norm(prompt_emb))
        image_rotary_emb = dit.pos_embed(img_shapes, txt_seq_lens, device=latents.device)

        if image_rotary_emb is not None:
            img_rope, txt_rope = image_rotary_emb
            if img_rope.shape[0] < image.shape[1]:
                pad_len = image.shape[1] - img_rope.shape[0]
                last_rope = img_rope[-1:].expand(pad_len, -1)
                img_rope = torch.cat([img_rope, last_rope], dim=0)
            image_rotary_emb = (img_rope, txt_rope)

        attention_mask = None

        style_kv = style_tok
        if input_tokens is not None:
            input_tok = input_tokens.to(device=image.device, dtype=image.dtype)
            style_kv = torch.cat([style_kv, input_tok], dim=1)

        film_params = None
        if style_film is not None and style_global is not None:
            sg = style_global.to(device=image.device, dtype=image.dtype)
            if input_global is not None:
                ig = input_global.to(device=image.device, dtype=image.dtype)
                film_cond = torch.cat([sg, ig], dim=-1)
            else:
                film_cond = torch.cat([sg, torch.zeros_like(sg)], dim=-1)
            film_params = style_film(film_cond)


        for block_idx, block in enumerate(dit.transformer_blocks):
            text, image = gradient_checkpoint_forward(
                block, False, False,
                image=image, text=text, temb=conditioning,
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
                enable_fp8_attention=enable_fp8_attention,
                modulate_index=modulate_index,
            )

            if style_cross_attn_layers is not None and crossattn_block_map is not None and block_idx in crossattn_block_map:
                ca_idx = crossattn_block_map[block_idx]
                image = style_cross_attn_layers[ca_idx](image, style_kv)

            if film_params is not None:
                shift, scale = film_params[block_idx]
                image = image * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


        if zero_cond_t:
            conditioning = conditioning.chunk(2, dim=0)[0]
        image = dit.norm_out(image, conditioning)
        image = dit.proj_out(image)
        image = image[:, :image_seq_len]

        latents_out = rearrange(
            image, "B (N H W) (C P Q) -> (B N) C (H P) (W Q)",
            H=height // 16, W=width // 16, P=2, Q=2, B=1,
        )
        return latents_out

    return model_fn_with_style






def compute_target_size(image, max_side):
    orig_w, orig_h = image.size
    scale = min(max_side / max(orig_w, orig_h), 1.0)
    target_width = max(int(orig_w * scale) // 16 * 16, 256)
    target_height = max(int(orig_h * scale) // 16 * 16, 256)
    return target_width, target_height


def parse_args():
    model_root = Path(os.environ.get("MODEL_ROOT", Path(__file__).resolve().parents[1] / "checkpoints"))
    parser = argparse.ArgumentParser(description="PairStyle inference with Qwen-Image-Edit-2511")
    parser.add_argument("--root", type=str,
                        default=str(model_root / "Qwen-Image-Edit-2511"),
                        help="Qwen-Image-Edit model root path")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Style-transfer v2 checkpoint path (e.g. epoch-9.safetensors)")
    parser.add_argument("--siglip_model_path", type=str,
                        default=str(model_root / "siglip-so400m-patch14-384"),
                        help="Path to SigLIP SO400M model directory (for from_pretrained)")
    parser.add_argument("--megastyle_encoder_path", type=str,
                        default=str(model_root / "MegaStyle" / "megastyle_encoder.pth"),
                        help="Path to MegaStyle encoder weights (.pth)")


    parser.add_argument("--edit_image", type=str, default=None,
                        help="Single query image path for baseline editing")
    parser.add_argument("--edit_images", nargs="+", default=None,
                        help="PairStyle paths in order: before, after, query. Use three images for style transfer.")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Editing instruction")


    parser.add_argument("--json_path", type=str, default=None,
                        help="JSON file for batch inference")
    parser.add_argument("--data_root", type=str, default="",
                        help="Base path for images referenced in JSON")


    parser.add_argument("--output_path", type=str, default="./style_transfer_megastyle_v2_output",
                        help="Output path (file for single, directory for batch)")


    parser.add_argument("--injection_mode", type=str, default="both",
                        choices=["token_only", "crossattn", "adaln", "both"])
    parser.add_argument("--lora_target_modules", type=str,
                        default="to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1")
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--crossattn_inner_dim", type=int, default=1152)
    parser.add_argument("--crossattn_num_heads", type=int, default=8)
    parser.add_argument("--crossattn_every_n_layers", type=int, default=4)
    parser.add_argument("--adaln_hidden_dim", type=int, default=512)
    parser.add_argument("--siglip_hidden_size", type=int, default=1152,
                        help="Hidden size of the SigLIP model (1152 for SO400M).")


    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--zero-cond-t", "--zero_cond_t", dest="zero_cond_t",
        action=argparse.BooleanOptionalAction, default=True,
        help="Enable zero-conditioning for edit/reference image tokens (default: enabled).",
    )
    parser.add_argument(
        "--edit-image-auto-resize", "--edit_image_auto_resize", dest="edit_image_auto_resize",
        action=argparse.BooleanOptionalAction, default=True,
        help="Resize edit images to the requested output size (default: enabled).",
    )
    parser.add_argument("--allow-partial-checkpoint", action="store_true",
                        help="Allow missing or unexpected checkpoint keys for an intentional warm start.")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def run_single_inference(
    pipe, style_encoder, style_cross_attn_layers, crossattn_block_map,
    style_film, edit_image, prompt,
    height, width, seed, args,
):
    device = pipe.device
    dtype = pipe.torch_dtype

    use_style = (isinstance(edit_image, list) and len(edit_image) >= 2
                 and style_encoder is not None)

    original_model_fn = pipe.model_fn
    if use_style:
        ref_pair = edit_image[:2]
        style_tokens, style_global = style_encoder(ref_pair, device=device, dtype=dtype)

        if len(edit_image) >= 3:
            input_img = edit_image[2]
        else:
            input_img = edit_image[0]
        input_tokens, input_global = style_encoder([input_img], device=device, dtype=dtype)

        style_model_fn = make_style_model_fn(
            pipe=pipe,
            style_cross_attn_layers=style_cross_attn_layers,
            crossattn_block_map=crossattn_block_map,
            style_film=style_film,
            style_tokens=style_tokens,
            style_global=style_global,
            input_tokens=input_tokens,
            input_global=input_global,
        )
        pipe.model_fn = style_model_fn

    try:
        return pipe(
            prompt,
            edit_image=edit_image,
            seed=seed,
            num_inference_steps=args.num_inference_steps,
            height=height,
            width=width,
            edit_image_auto_resize=args.edit_image_auto_resize,
            zero_cond_t=args.zero_cond_t,
        )
    finally:
        pipe.model_fn = original_model_fn


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def batch_settings_digest(args, model_files, model_dirs):

    if not Path(args.siglip_model_path).is_dir():
        return None
    files = list(model_files)
    for directory in model_dirs:
        files.extend(str(path) for path in Path(directory).rglob("*") if path.is_file())
    if args.megastyle_encoder_path and Path(args.megastyle_encoder_path).is_file():
        files.append(args.megastyle_encoder_path)
    assets = []
    for filename in sorted(files):
        path = Path(filename).resolve()
        stat = path.stat()
        assets.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    settings = {
        key: value for key, value in vars(args).items()
        if key not in {"output_path", "json_path", "edit_image", "edit_images", "prompt"}
    }
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps([code, torch.__version__, settings, assets], sort_keys=True).encode()).hexdigest()


def panel_request_digest(batch_digest, prompt, seed, images, target):
    if batch_digest is None:
        return None
    digest = hashlib.sha256(json.dumps([batch_digest, prompt, seed, target is not None]).encode())
    for image in images + ([target] if target is not None else []):
        digest.update(json.dumps(image.size).encode())
        digest.update(hashlib.sha256(image.tobytes()).digest())
    return digest.hexdigest()


def panel_matches_request(path, request_digest):
    if request_digest is None or not path.is_file():
        return False
    try:
        with Image.open(path) as existing:
            if existing.format != "PNG" or existing.info.get(PANEL_REQUEST_KEY) != request_digest:
                return False
            existing.verify()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


def save_panel(panel, path, request_digest=None):
    path = Path(path)
    image_format = Image.registered_extensions().get(path.suffix.lower())
    if image_format is None:
        raise ValueError(f"Unknown output image extension: {path.suffix!r}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        metadata = {}
        if request_digest is not None:
            png_info = PngImagePlugin.PngInfo()
            png_info.add_text(PANEL_REQUEST_KEY, request_digest)
            metadata["pnginfo"] = png_info
        panel.save(temporary, format=image_format, **metadata)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    from accelerate import Accelerator

    args = parse_args()

    accelerator = Accelerator(mixed_precision="bf16", cpu=args.device == "cpu")
    rank = accelerator.process_index
    world_size = accelerator.num_processes
    device = accelerator.device
    if args.device != "cpu" and device.type != "cuda":
        raise RuntimeError("PairStyle needs a CUDA device. Check CUDA_VISIBLE_DEVICES and PyTorch.")
    if args.max_side < 256 or args.num_inference_steps < 1:
        raise ValueError("--max_side must be at least 256 and --num_inference_steps must be positive")

    if args.json_path is not None:
        with open(args.json_path, encoding="utf-8") as stream:
            full_data_list = json.load(stream)
        if not isinstance(full_data_list, list) or not full_data_list:
            raise ValueError("Evaluation JSON must contain a nonempty array")
        for path in Path(args.output_path).glob("*.png"):
            if path.stem.isascii() and path.stem.isdecimal() and int(path.stem) >= len(full_data_list):
                raise ValueError(f"Output directory contains {path.name} outside the current manifest. "
                                 "Use a new output directory for the shorter run.")

    def print_rank0(*a, **k):
        if accelerator.is_main_process:
            print(*a, **k)


    print_rank0("[INFO] Loading Qwen-Image-Edit pipeline...")
    transformer_files = _sorted_glob(os.path.join(args.root, "transformer", "diffusion_pytorch_model*.safetensors"))
    text_encoder_files = _sorted_glob(os.path.join(args.root, "text_encoder", "model*.safetensors"))
    vae_file = os.path.join(args.root, "vae", "diffusion_pytorch_model.safetensors")
    tokenizer_path = os.path.join(args.root, "tokenizer")
    processor_path = os.path.join(args.root, "processor")
    batch_digest = None
    if args.json_path is not None:
        batch_digest = batch_settings_digest(
            args, [args.ckpt, vae_file, *transformer_files, *text_encoder_files],
            [tokenizer_path, processor_path, args.siglip_model_path],
        )

    pipe = QwenImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[
            ModelConfig(path=transformer_files),
            ModelConfig(path=text_encoder_files),
            ModelConfig(path=vae_file),
        ],
        tokenizer_config=ModelConfig(path=tokenizer_path),
        processor_config=ModelConfig(path=processor_path),
    )
    pipe.eval()


    print_rank0("[INFO] Injecting LoRA layers...")
    inject_lora_layers(pipe.dit, args.lora_target_modules, args.lora_rank, args.lora_alpha)
    lora_layers = [m for m in pipe.dit.modules() if isinstance(m, LoRALayer)]


    print_rank0("[INFO] Building StyleEncoder (SigLIP SO400M + MegaStyle)...")
    paper_conditioning = checkpoint_uses_pair_encoding(args.ckpt)
    style_encoder = StyleEncoder(
        siglip_hidden_size=args.siglip_hidden_size,
        dit_dim=3072,
        siglip_model_path=args.siglip_model_path,
        megastyle_encoder_path=args.megastyle_encoder_path,
        paper_conditioning=paper_conditioning,
    ).to(device=device, dtype=torch.bfloat16).eval()


    num_dit_layers = len(pipe.dit.transformer_blocks)
    style_cross_attn_layers = None
    crossattn_block_map = None
    style_film = None

    if args.injection_mode in ("crossattn", "both"):
        print_rank0(f"[INFO] Building StyleCrossAttentionLayers (every {args.crossattn_every_n_layers} blocks)...")
        crossattn_block_map = cross_attention_blocks(
            num_dit_layers, args.crossattn_every_n_layers, paper_conditioning,
        )
        style_cross_attn_layers = nn.ModuleList([
            StyleCrossAttentionLayer(
                dim=3072, inner_dim=args.crossattn_inner_dim,
                num_heads=args.crossattn_num_heads,
            )
            for _ in crossattn_block_map
        ]).to(device=device, dtype=torch.bfloat16).eval()

    if args.injection_mode in ("adaln", "both"):
        print_rank0("[INFO] Building StyleFiLMModulator...")
        style_film = StyleFiLMModulator(
            style_dim=args.siglip_hidden_size * 2,
            dit_dim=3072,
            num_layers=num_dit_layers, hidden_dim=args.adaln_hidden_dim,
        ).to(device=device, dtype=torch.bfloat16).eval()


    print_rank0(f"[INFO] Loading checkpoint: {args.ckpt}")
    load_style_transfer_checkpoint(
        args.ckpt,
        style_proj=style_encoder.style_proj,
        lora_layers=lora_layers,
        crossattn_layers=style_cross_attn_layers,
        film_modulator=style_film,
        allow_partial=args.allow_partial_checkpoint,
        pair_encoding=style_encoder.pair_encoding,
    )


    if args.json_path is not None:

        os.makedirs(args.output_path, exist_ok=True)

        start_idx = rank * len(full_data_list) // world_size
        end_idx = (rank + 1) * len(full_data_list) // world_size
        data_list = full_data_list[start_idx:end_idx]

        print_rank0(f"[INFO] Batch inference: {len(full_data_list)} total, "
                    f"{world_size} GPUs, {len(data_list)} per rank -> {args.output_path}")

        processed_count = 0
        skipped_count = 0
        failed_count = 0

        for idx_local, item in enumerate(data_list):
            idx_global = start_idx + idx_local
            save_name = f"{idx_global:06d}.png"
            save_path = Path(args.output_path) / save_name
            try:
                paths = item.get("edit_image", item.get("image"))
                if isinstance(paths, str):
                    paths = [paths]
                if not isinstance(paths, list) or len(paths) not in (1, 3):
                    raise ValueError("Expected one image or three paths ordered before, after, query")
                edit_image_list = [load_image(Path(args.data_root) / path) for path in paths]
                edit_image = edit_image_list if len(paths) == 3 else edit_image_list[0]
                gt_path = item.get("image") or item.get("target_images")
                if isinstance(gt_path, list):
                    gt_path = gt_path[0] if gt_path else None
                gt_img = load_image(Path(args.data_root) / gt_path) if gt_path else None
                prompt = item["prompt"]
                seed = item.get("seed", args.seed + idx_global)
                request_digest = panel_request_digest(batch_digest, prompt, seed, edit_image_list, gt_img)
                if panel_matches_request(save_path, request_digest):
                    skipped_count += 1
                    continue
                target_w, target_h = compute_target_size(edit_image_list[0], args.max_side)
                with torch.no_grad():
                    generated = run_single_inference(
                        pipe, style_encoder,
                        style_cross_attn_layers, crossattn_block_map, style_film,
                        edit_image, prompt,
                        height=target_h, width=target_w,
                        seed=seed, args=args,
                    )


                panels = [img.resize((target_w, target_h), Image.LANCZOS) for img in edit_image_list]
                panels.append(generated)
                if gt_img is not None:
                    panels.append(gt_img.resize((target_w, target_h), Image.LANCZOS))
                combined = Image.new("RGB", (target_w * len(panels), target_h))
                for i, panel in enumerate(panels):
                    combined.paste(panel, (target_w * i, 0))
                save_panel(combined, save_path, request_digest)

                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"[Rank {rank}] Processed {processed_count} | "
                          f"size={target_w}x{target_h}")
            except Exception as e:
                failed_count += 1
                print(f"[Rank {rank}] Error item {idx_global}: {type(e).__name__}: {e}", flush=True)

        counts = torch.tensor([processed_count, skipped_count, failed_count], device=device, dtype=torch.long)
        processed, skipped, failed = accelerator.reduce(counts, reduction="sum").tolist()
        print_rank0(f"\n[INFO] Done. output={args.output_path} | "
                    f"processed={processed} | skipped={skipped} | failed={failed}")
        if failed:
            raise SystemExit(1)

    else:

        if (args.edit_image is None and args.edit_images is None) or args.prompt is None:
            raise ValueError("Must provide --edit_image or --edit_images, together with --prompt")
        if args.edit_image is not None and args.edit_images is not None:
            raise ValueError("Use only one of --edit_image and --edit_images")
        image_paths = args.edit_images if args.edit_images is not None else [args.edit_image]
        if len(image_paths) not in (1, 3):
            raise ValueError("--edit_images expects exactly three paths: before after query")
        edit_image = [load_image(path) for path in image_paths]
        edit_input = edit_image if len(edit_image) == 3 else edit_image[0]
        target_w, target_h = compute_target_size(edit_image[0], args.max_side)
        print_rank0(f"[INFO] Single inference: {target_w}x{target_h}, mode={args.injection_mode}")

        with torch.no_grad():
            generated = run_single_inference(
                pipe, style_encoder,
                style_cross_attn_layers, crossattn_block_map, style_film,
                edit_input, args.prompt,
                height=target_h, width=target_w,
                seed=args.seed, args=args,
            )

        output_dir = os.path.dirname(args.output_path) or "."
        os.makedirs(output_dir, exist_ok=True)

        panels = [img.resize((target_w, target_h), Image.LANCZOS) for img in edit_image]
        panels.append(generated)
        combined = Image.new("RGB", (target_w * len(panels), target_h))
        for i, panel in enumerate(panels):
            combined.paste(panel, (target_w * i, 0))
        save_panel(combined, args.output_path)
        print_rank0(f"[INFO] Saved to {args.output_path}")


if __name__ == "__main__":
    main()
