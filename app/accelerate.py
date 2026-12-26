"""Z-Image per-instance acceleration. No global changes to Diffusers dispatch."""

from pathlib import Path

import torch
from loguru import logger

from app.config import ModelName


class RealRope:
    """Cache the original rotation table once, represented as real pairs for compile."""

    def __init__(self, original, device):
        tables = original.precompute_freqs_cis(
            original.axes_dims, original.axes_lens, theta=original.theta
        )
        self.tables = tuple(torch.view_as_real(t).to(device) for t in tables)

    def __call__(self, ids):
        return torch.cat(
            [table[ids[:, axis]] for axis, table in enumerate(self.tables)], dim=-2
        )


def rotate(x, freqs):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    c, d = freqs.unsqueeze(2).unbind(-1)
    return torch.stack((a * c - b * d, b * c + a * d), dim=-1).flatten(-2).to(x.dtype)


class RealAttention:
    """Z-Image self-attention with real RoPE and the original padding mask."""

    def __init__(self, original):
        self._attention_backend = original._attention_backend
        self._parallel_config = original._parallel_config

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        freqs_cis=None,
    ):
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        q, k, v = (
            layer(hidden_states).unflatten(-1, (attn.heads, -1))
            for layer in (attn.to_q, attn.to_k, attn.to_v)
        )
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        if freqs_cis is not None:
            q, k = rotate(q, freqs_cis), rotate(k, freqs_cis)
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        x = dispatch_attention_fn(
            q,
            k.to(q.dtype),
            v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        x = x.flatten(2, 3).to(q.dtype)
        for layer in attn.to_out:
            x = layer(x)
        return x


def enable_real_rope(transformer, device):
    from diffusers.models.transformers.transformer_z_image import (
        ZSingleStreamAttnProcessor,
    )

    layers = [m for m in transformer.modules() if hasattr(m, "processor")]
    if not layers or not all(
        isinstance(m.processor, ZSingleStreamAttnProcessor) for m in layers
    ):
        raise RuntimeError(
            "Unexpected Z-Image attention processor. Disable torch.compile for this checkpoint"
        )
    transformer.rope_embedder = RealRope(transformer.rope_embedder, device)
    for layer in layers:
        layer.set_processor(RealAttention(layer.processor))


def _load_fp8_file(transformer, checkpoint):
    """Only accept unscaled FP8. Reject partial tensors, foreign scales and shape mismatches."""
    from diffusers.loaders.single_file_utils import (
        convert_z_image_transformer_checkpoint_to_diffusers,
    )
    from safetensors.torch import load_file

    raw = load_file(checkpoint, device="cpu")
    if not any(
        v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) for v in raw.values()
    ):
        raise ValueError("Expected an unscaled Float8 checkpoint")
    if any("scale" in k or "quant_map" in k for k in raw):
        raise ValueError(
            "Unsupported scaled FP8 format. Use fp8-dynamic with the original weights"
        )
    state = {k.removeprefix("model.diffusion_model."): v for k, v in raw.items()}
    if any(k.endswith(".attention.qkv.weight") for k in state):
        state = convert_z_image_transformer_checkpoint_to_diffusers(state)
    else:
        state = {
            k.replace(".q_norm.", ".norm_q.").replace(".k_norm.", ".norm_k."): v
            for k, v in state.items()
        }
    # Copy into BF16 parameters first. TorchAO calculates the proper activation/weight
    # scales instead of mutating private tensor fields or assuming scale=1.
    transformer.load_state_dict(state, strict=True)


def fp8_linear(layer, name):
    """Keep timestep, caption, modulation, and output layers at their original precision."""
    return (
        isinstance(layer, torch.nn.Linear)
        and (".attention." in name or ".feed_forward." in name)
        and layer.in_features % 16 == 0
        and layer.out_features % 16 == 0
    )


def quantize_transformer(transformer, settings):
    if not settings.precision.startswith("fp8"):
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError(
            "FP8 requires a compatible NVIDIA GPU (SM 8.9+). Try ZIMAGE_PRECISION=bf16"
        )
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8Tensor,
        quantize_,
    )

    if settings.precision == "fp8":
        _load_fp8_file(transformer, settings.fp8_file)
    transformer.to("cuda")
    quantize_(
        transformer, Float8DynamicActivationFloat8WeightConfig(), filter_fn=fp8_linear
    )
    count = sum(isinstance(p, Float8Tensor) for p in transformer.parameters())
    if not count:
        raise RuntimeError("TorchAO did not create any FP8 parameters")
    logger.info("TorchAO FP8 enabled on {} parameters", count)


def attach_lora(pipe, path, scale):
    from hashlib import sha256

    path = Path(path)
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    pipe.load_lora_weights(
        str(path.parent),
        weight_name=path.name,
        adapter_name="style",
        local_files_only=True,
        use_safetensors=True,
    )
    if "style" not in pipe.get_list_adapters().get("transformer", []):
        raise RuntimeError("No compatible Z-Image transformer adapter found")
    pipe.set_adapters("style", scale)
    return f"style-{digest.hexdigest()[:12]}@{scale:g}"


def load_pipeline(model, root, settings, dtype):
    from diffusers import ZImagePipeline

    if model == ModelName.NITRO:
        from app.nitro import load_nitro

        return load_nitro(dtype)
    extras = {}
    if model == ModelName.ZIMAGE_TURBO_GGUF:
        from diffusers import GGUFQuantizationConfig, ZImageTransformer2DModel

        extras["transformer"] = ZImageTransformer2DModel.from_single_file(
            settings.gguf_file,
            config=str(root),
            subfolder="transformer",
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype,
            local_files_only=True,
        )
    return ZImagePipeline.from_pretrained(
        str(root), torch_dtype=dtype, local_files_only=True, **extras
    )
