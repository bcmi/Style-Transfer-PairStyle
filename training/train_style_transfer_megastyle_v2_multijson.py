
import argparse
import json
import os
import random
from pathlib import Path

import accelerate
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from tqdm import tqdm
from diffsynth.core import UnifiedDataset, gradient_checkpoint_forward
from diffsynth.core.loader.file import load_adapter_checkpoint
from diffsynth.models.pairstyle_encoder import StyleEncoder, checkpoint_uses_pair_encoding, cross_attention_blocks
from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from diffsynth.diffusion import *
from diffsynth.core.data.operators import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"






class MultiJsonSamplingDataset(torch.utils.data.Dataset):

    def __init__(
        self,
        json_paths,
        ratios,
        base_path="",
        data_file_keys=tuple(),
        main_data_operator=lambda x: x,
        special_operator_map=None,
        seed=42,
    ):
        self.base_path = base_path
        self.data_file_keys = data_file_keys
        self.main_data_operator = main_data_operator
        self.special_operator_map = {} if special_operator_map is None else special_operator_map

        self.sources = []
        if len(json_paths) != len(ratios):
            raise ValueError(
                f"json_paths and ratios must have the same length, got {len(json_paths)} and {len(ratios)}"
            )
        for path, ratio in zip(json_paths, ratios):
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(f"Sampling ratio must be between 0 and 1, got {ratio} for {path}")
            with open(path, encoding="utf-8") as f:
                items = json.load(f)
            if not isinstance(items, list):
                raise ValueError(f"Dataset manifest must contain a JSON list: {path}")
            path = Path(path)
            if path.parent.name == "metadata":
                order_path = path.parent.parent / "sampling" / path.name
                if order_path.is_file():
                    with order_path.open(encoding="utf-8") as f:
                        order = json.load(f)
                    if not isinstance(order, list) or not order or any(
                        type(index) is not int or not 0 <= index < len(items) for index in order
                    ):
                        raise ValueError(f"Invalid source row indices in {order_path}")
                    items = [items[index] for index in order]
            self.sources.append({
                "path": path,
                "items": items,
                "ratio": ratio,
            })
            print(f"[MultiJsonSamplingDataset] Loaded {path}: {len(items)} items, ratio={ratio}")

        self.rng = random.Random(seed)
        self.data = []
        self.resample()

    def resample(self):
        self.data = []
        for src in self.sources:
            n = len(src["items"])
            if src["ratio"] == 0 or n == 0:
                print(f"[MultiJsonSamplingDataset] Skipped {os.path.basename(src['path'])}: ratio={src['ratio']}, items={n}")
                continue
            k = min(n, max(1, int(n * src["ratio"])))
            sampled = self.rng.sample(src["items"], k)
            self.data.extend(sampled)
            print(f"[MultiJsonSamplingDataset] Sampled {k}/{n} from {os.path.basename(src['path'])}")
        self.rng.shuffle(self.data)
        if not self.data:
            raise ValueError("MultiJsonSamplingDataset has no samples after applying ratios")
        print(f"[MultiJsonSamplingDataset] Total samples this epoch: {len(self.data)}")

    def __getitem__(self, data_id):
        if not self.data:
            raise IndexError("MultiJsonSamplingDataset is empty")
        data = self.data[data_id % len(self.data)].copy()
        for key in self.data_file_keys:
            if key in data:
                if key in self.special_operator_map:
                    data[key] = self.special_operator_map[key](data[key])
                elif key in self.data_file_keys:
                    data[key] = self.main_data_operator(data[key])
        return data

    def __len__(self):
        return len(self.data)






def launch_training_task_multijson(
    accelerator,
    dataset,
    model,
    model_logger,
    learning_rate=1e-5,
    weight_decay=1e-2,
    num_workers=1,
    save_steps=None,
    num_epochs=1,
    args=None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    for epoch_id in range(num_epochs):
        if epoch_id > 0:
            dataset.resample()

        dataloader = torch.utils.data.DataLoader(
            dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers,
        )
        dataloader = accelerator.prepare(dataloader)

        if accelerator.is_main_process:
            print(f"\n[Epoch {epoch_id}] Training on {len(dataset)} samples")

        for data in tqdm(dataloader, disable=not accelerator.is_main_process):
            with accelerator.accumulate(model):
                loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                if accelerator.sync_gradients:
                    model_logger.on_step_end(accelerator, model, save_steps)

        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)

    model_logger.on_training_end(accelerator, model, save_steps)






class LoRALayer(nn.Module):
    def __init__(self, original_layer: nn.Linear, rank=64, alpha=128):
        super().__init__()
        self.original_layer = original_layer
        self.rank = rank

        w = original_layer.weight
        dtype = w.dtype
        device = w.device
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        self.register_buffer("scale", torch.tensor(alpha / rank, dtype=dtype, device=device))

        self.lora_A = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_out = self.original_layer(x)
        lora_out = self.lora_B(self.lora_A(x)) * self.scale
        return base_out + lora_out






class StyleCrossAttentionLayer(nn.Module):
    def __init__(self, dim=3072, inner_dim=768, num_heads=8, paper_conditioning=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads

        self.q_proj = nn.Linear(dim, inner_dim)
        self.k_proj = nn.Linear(dim, inner_dim)
        self.v_proj = nn.Linear(dim, inner_dim)
        self.out_proj = nn.Linear(inner_dim, dim)
        if not paper_conditioning:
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
            nn.Linear(style_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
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






class LatentStyleLoss(nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def gram_matrix(x):
        B, C, H, W = x.shape
        features = x.view(B, C, H * W)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram / (C * H * W)

    def forward(self, pred_latents, target_latents):
        return F.mse_loss(
            self.gram_matrix(pred_latents.float()),
            self.gram_matrix(target_latents.float()),
        )






class StyleTransferTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=64, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        zero_cond_t=False,
        lora_alpha=128,
        siglip_model_path=None,
        megastyle_encoder_path=None,
        injection_mode="both",
        crossattn_inner_dim=1152,
        crossattn_num_heads=8,
        crossattn_every_n_layers=4,
        adaln_hidden_dim=512,
        style_loss_weight=0.0,
        siglip_hidden_size=1152,
        resume_checkpoint=None,
        allow_partial_checkpoint=False,
        conditioning_layout="archived",
    ):
        super().__init__()
        self.siglip_hidden_size = siglip_hidden_size
        self.paper_conditioning = conditioning_layout == "paper"

        CKPTS_BASE = os.environ.get(
            "DELTAEDIT_CKPTS_DIR", os.environ.get("MODEL_ROOT", str(Path(__file__).resolve().parents[1] / "checkpoints"))
        )
        ROOT = os.path.join(CKPTS_BASE, "Qwen-Image-Edit-2511")
        print(f"[StyleTransfer-v2] Loading model from: {ROOT}")
        transformer_files = sorted([
            os.path.join(ROOT, "transformer", f"diffusion_pytorch_model-0000{i}-of-00005.safetensors")
            for i in range(1, 6)
        ])
        text_encoder_files = sorted([
            os.path.join(ROOT, "text_encoder", f"model-0000{i}-of-00004.safetensors")
            for i in range(1, 5)
        ])
        vae_file = os.path.join(ROOT, "vae", "diffusion_pytorch_model.safetensors")
        if not os.path.isfile(vae_file):
            raise FileNotFoundError(f"Missing VAE file: {vae_file}")

        model_configs = [
            ModelConfig(path=transformer_files),
            ModelConfig(path=text_encoder_files),
            ModelConfig(path=vae_file),
        ]
        tokenizer_config = ModelConfig(path=tokenizer_path or f"{ROOT}/tokenizer")
        processor_config = ModelConfig(path=processor_path or f"{ROOT}/processor")

        self.pipe = QwenImagePipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            processor_config=processor_config,
        )
        self.pipe.scheduler.set_timesteps(1000, training=True)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model=None)

        self.target_modules_list = [m.strip() for m in lora_target_modules.split(",") if m.strip()]
        self.inject_lora_layers(self.pipe.dit, rank=lora_rank, alpha=lora_alpha)

        self.style_encoder = StyleEncoder(
            siglip_hidden_size=siglip_hidden_size,
            dit_dim=3072,
            siglip_model_path=siglip_model_path,
            megastyle_encoder_path=megastyle_encoder_path,
            paper_conditioning=self.paper_conditioning,
        ).to(device=device, dtype=torch.bfloat16)

        self.injection_mode = injection_mode
        num_dit_layers = len(self.pipe.dit.transformer_blocks)

        if injection_mode in ("crossattn", "both"):
            self._crossattn_block_map = cross_attention_blocks(
                num_dit_layers, crossattn_every_n_layers, self.paper_conditioning,
            )
            self.style_cross_attn_layers = nn.ModuleList([
                StyleCrossAttentionLayer(
                    dim=3072, inner_dim=crossattn_inner_dim, num_heads=crossattn_num_heads,
                    paper_conditioning=self.paper_conditioning,
                )
                for _ in self._crossattn_block_map
            ]).to(device=device, dtype=torch.bfloat16)
        else:
            self.style_cross_attn_layers = None
            self._crossattn_block_map = {}

        if injection_mode in ("adaln", "both"):
            self.style_film = StyleFiLMModulator(
                style_dim=siglip_hidden_size * 2,
                dit_dim=3072,
                num_layers=num_dit_layers, hidden_dim=adaln_hidden_dim,
            ).to(device=device, dtype=torch.bfloat16)
        else:
            self.style_film = None

        self.style_loss_weight = style_loss_weight
        if style_loss_weight > 0:
            self.style_loss_fn = LatentStyleLoss()
        else:
            self.style_loss_fn = None

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.zero_cond_t = zero_cond_t

        if lora_checkpoint and lora_checkpoint.strip():
            self.load_lora_weights(lora_checkpoint.strip())

        self.pipe.dit.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.vae.requires_grad_(False)

        self.style_encoder.vision_model.requires_grad_(False)
        self.style_encoder.style_proj.requires_grad_(True)

        self.lora_layers = nn.ModuleList([m for m in self.pipe.dit.modules() if isinstance(m, LoRALayer)])
        for m in self.lora_layers:
            m.original_layer.requires_grad_(False)
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)

        if self.style_cross_attn_layers is not None:
            self.style_cross_attn_layers.requires_grad_(True)
        if self.style_film is not None:
            self.style_film.requires_grad_(True)

        saveable = [self.style_encoder.style_proj, *list(self.lora_layers)]
        if self.style_cross_attn_layers is not None:
            saveable.extend(list(self.style_cross_attn_layers))
        if self.style_film is not None:
            saveable.append(self.style_film)
        if self.style_encoder.pair_encoding is not None:
            saveable.append(self.style_encoder.pair_encoding)
        self._saveable_modules = nn.ModuleList(saveable)
        self._build_save_key_mapping()

        if resume_checkpoint and resume_checkpoint.strip():
            self._resume_from_checkpoint(resume_checkpoint.strip(), allow_partial=allow_partial_checkpoint)

        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[StyleTransfer-v2] Total trainable params: {total_params:,}")
        print(f"[StyleTransfer-v2] LoRA layers: {len(self.lora_layers)}, rank: {lora_rank}, alpha: {lora_alpha}")
        print(f"[StyleTransfer-v2] Injection mode: {injection_mode}")

    def inject_lora_layers(self, model, rank, alpha):
        if len(self.target_modules_list) == 0:
            raise ValueError("`--lora_target_modules` is empty, cannot inject LoRA layers.")

        to_replace = []
        for name, module in list(model.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            if any(name.endswith(target) for target in self.target_modules_list):
                if "." in name:
                    parent_name, child_name = name.rsplit(".", 1)
                    parent = model.get_submodule(parent_name)
                else:
                    parent = model
                    child_name = name
                to_replace.append((parent, child_name, module))

        for parent, child_name, linear in to_replace:
            lora_layer = LoRALayer(original_layer=linear, rank=rank, alpha=alpha)
            setattr(parent, child_name, lora_layer)
        print(f"[StyleTransfer-v2] Replaced {len(to_replace)} Linear layers with LoRALayer.")

    def _find_weight_in_sd(self, sd, module_name, suffixes):
        for suffix in suffixes:
            key = f"pipe.dit.{module_name}.{suffix}"
            if key in sd:
                return sd[key]
            key = f"{module_name}.{suffix}"
            if key in sd:
                return sd[key]
        return None

    def load_lora_weights(self, ckpt_path):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"LoRA checkpoint not found: {ckpt_path}")
        sd = load_file(ckpt_path)
        matched = []
        total = 0
        for name, module in self.pipe.dit.named_modules():
            if not isinstance(module, LoRALayer):
                continue
            total += 1
            wa = self._find_weight_in_sd(sd, name, ["lora_A.weight", "lora_A.default.weight"])
            wb = self._find_weight_in_sd(sd, name, ["lora_B.weight", "lora_B.default.weight"])
            if (wa is None) != (wb is None):
                raise RuntimeError(f"Incomplete LoRA pair in {ckpt_path}: {name}")
            if wa is not None and wb is not None:
                if wa.shape != module.lora_A.weight.shape or wb.shape != module.lora_B.weight.shape:
                    raise RuntimeError(f"LoRA shape mismatch in {ckpt_path}: {name}")
                matched.append((module, wa, wb))
        if not matched:
            raise RuntimeError(f"No matching LoRA pairs in {ckpt_path}")
        with torch.no_grad():
            for module, wa, wb in matched:
                module.lora_A.weight.copy_(wa)
                module.lora_B.weight.copy_(wb)
        print(f"[StyleTransfer-v2] Loaded LoRA weights from {ckpt_path}, {len(matched)}/{total} layers")

    def _build_save_key_mapping(self):
        ptr_to_save_name = {}
        for name, param in self._saveable_modules.named_parameters():
            ptr_to_save_name[param.data_ptr()] = name
        self._full_to_save_name = {}
        for full_name, param in self.named_parameters():
            save_name = ptr_to_save_name.get(param.data_ptr())
            if save_name is not None:
                self._full_to_save_name[full_name] = save_name

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_names = self.trainable_param_names()
        result = {}
        for full_name in trainable_names:
            if full_name in state_dict and full_name in self._full_to_save_name:
                result[self._full_to_save_name[full_name]] = state_dict[full_name]
        return result

    def _resume_from_checkpoint(self, ckpt_path, *, allow_partial=False):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        modules = self._saveable_modules
        checkpoint_paper = checkpoint_uses_pair_encoding(ckpt_path)
        warm_start = self.paper_conditioning and not checkpoint_paper
        if warm_start:
            modules = modules[:-1]
        elif checkpoint_paper and not self.paper_conditioning:
            raise RuntimeError("Choose the paper conditioning layout for this checkpoint.")
        loaded = load_adapter_checkpoint(modules, ckpt_path, allow_partial=allow_partial)
        if warm_start and self.style_cross_attn_layers is not None:
            for layer in self.style_cross_attn_layers:
                parameters = (layer.scale, layer.out_proj.weight, layer.out_proj.bias)
                if not any(torch.count_nonzero(parameter).item() for parameter in parameters):
                    layer.out_proj.reset_parameters()
        print(f"[StyleTransfer-v2] Loaded {loaded} trainable weights from {ckpt_path}")

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": ""}
        inputs_shared = {
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "edit_image_auto_resize": True,
            "zero_cond_t": self.zero_cond_t,
        }
        if isinstance(data["image"], list):
            inputs_shared.update({
                "input_image": data["image"],
                "height": data["image"][0].size[1],
                "width": data["image"][0].size[0],
            })
        else:
            inputs_shared.update({
                "input_image": data["image"],
                "height": data["image"].size[1],
                "width": data["image"].size[0],
            })
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def _model_fn_with_style(self, models, style_tokens, style_global=None,
                              input_tokens=None, input_global=None, **inputs):
        from einops import rearrange
        from math import prod

        dit = models.get("dit") or self.pipe.dit
        latents = inputs["latents"]
        timestep = inputs["timestep"]
        prompt_emb = inputs["prompt_emb"]
        prompt_emb_mask = inputs["prompt_emb_mask"]
        height = inputs["height"]
        width = inputs["width"]
        zero_cond_t = inputs.get("zero_cond_t", False)
        enable_fp8_attention = inputs.get("enable_fp8_attention", False)
        use_gradient_checkpointing = inputs.get("use_gradient_checkpointing", False)
        use_gradient_checkpointing_offload = inputs.get("use_gradient_checkpointing_offload", False)
        edit_latents = inputs.get("edit_latents", None)
        layer_input_latents = inputs.get("layer_input_latents", None)
        context_latents = inputs.get("context_latents", None)

        layer_num = inputs.get("layer_num", None)
        if layer_num is None:
            layer_num = 1
            img_shapes = [(1, latents.shape[2] // 2, latents.shape[3] // 2)]
        else:
            layer_num = layer_num + 1
            img_shapes = [(1, latents.shape[2] // 2, latents.shape[3] // 2)] * layer_num

        txt_seq_lens = prompt_emb_mask.sum(dim=1).tolist()
        ts = timestep / 1000

        image = rearrange(
            latents, "(B N) C (H P) (W Q) -> B (N H W) (C P Q)",
            H=height // 16, W=width // 16, P=2, Q=2, N=layer_num
        )
        image_seq_len = image.shape[1]

        if context_latents is not None:
            img_shapes += [(context_latents.shape[0], context_latents.shape[2] // 2, context_latents.shape[3] // 2)]
            context_image = rearrange(
                context_latents, "B C (H P) (W Q) -> B (H W) (C P Q)",
                H=context_latents.shape[2] // 2, W=context_latents.shape[3] // 2, P=2, Q=2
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
            layer_num = layer_num + 1
            img_shapes += [(layer_input_latents.shape[0], layer_input_latents.shape[2] // 2, layer_input_latents.shape[3] // 2)]
            layer_input_latents = rearrange(layer_input_latents, "B C (H P) (W Q) -> B (H W) (C P Q)", P=2, Q=2)
            image = torch.cat([image, layer_input_latents], dim=1)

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
            else torch.tensor([0]).to(device=image.device, dtype=torch.long)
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
        if self.style_film is not None and style_global is not None:
            sg = style_global.to(device=image.device, dtype=image.dtype)
            if input_global is not None:
                ig = input_global.to(device=image.device, dtype=image.dtype)
                film_cond = torch.cat([sg, ig], dim=-1)
            else:
                film_cond = torch.cat([sg, torch.zeros_like(sg)], dim=-1)
            film_params = self.style_film(film_cond)

        for block_idx, block in enumerate(dit.transformer_blocks):
            text, image = gradient_checkpoint_forward(
                block, use_gradient_checkpointing, use_gradient_checkpointing_offload,
                image=image, text=text, temb=conditioning,
                image_rotary_emb=image_rotary_emb,
                attention_mask=attention_mask,
                enable_fp8_attention=enable_fp8_attention,
                modulate_index=modulate_index,
            )

            if self.style_cross_attn_layers is not None and block_idx in self._crossattn_block_map:
                ca_idx = self._crossattn_block_map[block_idx]
                image = self.style_cross_attn_layers[ca_idx](image, style_kv)

            if film_params is not None:
                shift, scale = film_params[block_idx]
                image = image * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

        if zero_cond_t:
            conditioning = conditioning.chunk(2, dim=0)[0]
        image = dit.norm_out(image, conditioning)
        image = dit.proj_out(image)

        image = image[:, :image_seq_len]

        latents = rearrange(
            image, "B (N H W) (C P Q) -> (B N) C (H P) (W Q)",
            H=height // 16, W=width // 16, P=2, Q=2, B=1
        )
        return latents

    def compute_style_loss(self, pipe, style_tokens, style_global,
                           input_tokens=None, input_global=None, **inputs):
        timesteps = pipe.scheduler.timesteps
        num_ts = len(timesteps)
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * num_ts)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * num_ts)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,), device="cpu").item()
        timestep = timesteps[timestep_id]
        if timestep.ndim == 0:
            timestep = timestep.view(1)
        timestep = timestep.to(device=pipe.device, dtype=pipe.torch_dtype)

        input_latents = inputs["input_latents"]
        noise = torch.randn_like(input_latents)
        inputs["latents"] = pipe.scheduler.add_noise(input_latents, noise, timestep)
        target = pipe.scheduler.training_target(input_latents, noise, timestep)

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        noise_pred = self._model_fn_with_style(
            models=models,
            style_tokens=style_tokens,
            style_global=style_global,
            input_tokens=input_tokens,
            input_global=input_global,
            **inputs,
            timestep=timestep,
        )

        loss_fm = F.mse_loss(noise_pred.float(), target.float())
        loss = loss_fm * pipe.scheduler.training_weight(timestep)

        if self.style_loss_fn is not None and self.style_loss_weight > 0:
            loss_style = self.style_loss_fn(noise_pred, target)
            loss = loss + self.style_loss_weight * loss_style

        return loss

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)

        inputs_shared, inputs_posi, inputs_nega = inputs
        inputs_shared = self.transfer_data_to_device(inputs_shared, self.pipe.device, self.pipe.torch_dtype)
        inputs_posi = self.transfer_data_to_device(inputs_posi, self.pipe.device, self.pipe.torch_dtype)
        inputs_nega = self.transfer_data_to_device(inputs_nega, self.pipe.device, self.pipe.torch_dtype)

        for unit in self.pipe.units:
            if "Diffusion" in str(type(unit)):
                break
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(
                unit, self.pipe, inputs_shared, inputs_posi, inputs_nega
            )

        if "input_latents" not in inputs_shared:
            raise RuntimeError("`input_latents` not found. Cannot compute loss.")

        edit_image_data = data.get("edit_image")
        if isinstance(edit_image_data, list) and len(edit_image_data) >= 2:
            ref_pair = edit_image_data[:2]
            style_tokens, style_global = self.style_encoder(
                ref_pair, device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )

            if len(edit_image_data) >= 3:
                input_img = edit_image_data[2]
            else:
                input_img = edit_image_data[0]
            input_tokens, input_global = self.style_encoder(
                [input_img], device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )
        else:
            batch_size = inputs_shared["input_latents"].shape[0]
            style_tokens = torch.zeros(
                batch_size, 1, 3072,
                device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )
            style_global = torch.zeros(
                batch_size, self.siglip_hidden_size,
                device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )
            input_tokens = torch.zeros(
                batch_size, 1, 3072,
                device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )
            input_global = torch.zeros(
                batch_size, self.siglip_hidden_size,
                device=self.pipe.device, dtype=self.pipe.torch_dtype,
            )

        return self.compute_style_loss(
            self.pipe,
            style_tokens=style_tokens,
            style_global=style_global,
            input_tokens=input_tokens,
            input_global=input_global,
            **inputs_shared,
            **inputs_posi,
        )






def style_transfer_parser():
    parser = argparse.ArgumentParser(description="Style-transfer LoRA training (MegaStyle v2) - Multi-JSON version.")
    parser = add_general_config(parser)
    parser = add_image_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--processor_path", type=str, default=None)
    parser.add_argument("--zero_cond_t", default=False, action="store_true")
    parser.add_argument("--lora_alpha", type=int, default=128)

    parser.add_argument("--siglip_model_path", type=str, default=None)
    parser.add_argument("--megastyle_encoder_path", type=str, default=None)
    parser.add_argument("--siglip_hidden_size", type=int, default=1152)
    parser.add_argument("--injection_mode", type=str, default="both",
                        choices=["token_only", "crossattn", "adaln", "both"])
    parser.add_argument("--crossattn_inner_dim", type=int, default=1152)
    parser.add_argument("--crossattn_num_heads", type=int, default=8)
    parser.add_argument("--crossattn_every_n_layers", type=int, default=4)
    parser.add_argument("--adaln_hidden_dim", type=int, default=512)
    parser.add_argument("--style_loss_weight", type=float, default=0.0)
    parser.add_argument("--resume_checkpoint", type=str, default=None)
    parser.add_argument("--conditioning-layout", choices=("paper", "archived"), default="archived")
    parser.add_argument("--allow-partial-checkpoint", action="store_true",
                        help="Allow an intentional partial adapter warm start. Shapes must still match.")


    parser.add_argument("--multi_dataset_paths", type=str, default=None,
                        help="Comma-separated paths to multiple JSON training data files. "
                             "When set, --dataset_metadata_path is ignored.")
    parser.add_argument("--multi_dataset_ratios", type=str, default=None,
                        help="Comma-separated sampling ratios for each JSON file (0.0-1.0). "
                             "E.g. '0.8,0.5' means 80%% of file1 and 50%% of file2 per epoch.")
    parser.add_argument("--multi_dataset_seed", type=int, default=42,
                        help="Random seed for multi-dataset sampling reproducibility.")
    return parser






if __name__ == "__main__":
    parser = style_transfer_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(
            find_unused_parameters=args.find_unused_parameters
        )],
    )


    main_data_operator = UnifiedDataset.default_image_operator(
        base_path=args.dataset_base_path,
        max_pixels=args.max_pixels,
        height=args.height,
        width=args.width,
        height_division_factor=16,
        width_division_factor=16,
    )
    special_operator_map = {
        "layer_input_image": (
            ToAbsolutePath(args.dataset_base_path)
            >> LoadImage(convert_RGB=False, convert_RGBA=True)
            >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)
        ),
        "image": RouteByType(operator_map=[
            (str, ToAbsolutePath(args.dataset_base_path)
                  >> LoadImage()
                  >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)),
            (list, SequencialProcess(
                ToAbsolutePath(args.dataset_base_path)
                >> LoadImage(convert_RGB=False, convert_RGBA=True)
                >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)
            )),
        ]),
    }

    use_multi = args.multi_dataset_paths is not None

    if use_multi:
        json_paths = [p.strip() for p in args.multi_dataset_paths.split(",")]
        if args.multi_dataset_ratios is not None:
            ratios = [float(r.strip()) for r in args.multi_dataset_ratios.split(",")]
        else:
            ratios = [1.0] * len(json_paths)

        if len(ratios) != len(json_paths):
            raise ValueError(
                f"Number of ratios ({len(ratios)}) must match number of dataset paths ({len(json_paths)}). "
                f"Paths: {json_paths}, Ratios: {ratios}"
            )

        dataset = MultiJsonSamplingDataset(
            json_paths=json_paths,
            ratios=ratios,
            base_path=args.dataset_base_path,
            data_file_keys=args.data_file_keys.split(","),
            main_data_operator=main_data_operator,
            special_operator_map=special_operator_map,
            seed=args.multi_dataset_seed,
        )
    else:
        dataset = UnifiedDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.dataset_metadata_path,
            repeat=args.dataset_repeat,
            data_file_keys=args.data_file_keys.split(","),
            main_data_operator=main_data_operator,
            special_operator_map=special_operator_map,
        )

    model = StyleTransferTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        processor_path=args.processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device=accelerator.device,
        zero_cond_t=args.zero_cond_t,
        lora_alpha=args.lora_alpha,
        siglip_model_path=args.siglip_model_path,
        megastyle_encoder_path=args.megastyle_encoder_path,
        siglip_hidden_size=args.siglip_hidden_size,
        injection_mode=args.injection_mode,
        crossattn_inner_dim=args.crossattn_inner_dim,
        crossattn_num_heads=args.crossattn_num_heads,
        crossattn_every_n_layers=args.crossattn_every_n_layers,
        adaln_hidden_dim=args.adaln_hidden_dim,
        style_loss_weight=args.style_loss_weight,
        resume_checkpoint=args.resume_checkpoint,
        allow_partial_checkpoint=args.allow_partial_checkpoint,
        conditioning_layout=args.conditioning_layout,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=None,
    )

    if use_multi:
        launch_training_task_multijson(accelerator, dataset, model, model_logger, args=args)
    else:
        launcher_map = {
            "sft:data_process": launch_data_process_task,
            "direct_distill:data_process": launch_data_process_task,
            "sft": launch_training_task,
            "sft:train": launch_training_task,
            "direct_distill": launch_training_task,
            "direct_distill:train": launch_training_task,
        }
        launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
