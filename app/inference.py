"""Single-worker Z-Image inference. All CUDA operations run on the GPU worker."""

import gc
import io
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger
from PIL import Image

from app import nitro
from app.accelerate import (
    attach_lora,
    enable_real_rope,
    load_pipeline,
    quantize_transformer,
)
from app.config import (
    DEFAULT_NEGATIVE_PROMPT,
    MODEL_DEFAULTS,
    MODEL_REPO_MAP,
    ModelMode,
    ModelName,
)
from app.options import Settings, flag


@dataclass(frozen=True)
class Render:
    data: bytes
    headers: dict[str, str]


def setup_vae(pipe):
    """TRT is opt-in. Never silently report that an unavailable engine ran."""
    if flag("ZIMAGE_TINY_VAE"):
        raise ValueError(
            "The old 4-channel SDXL Tiny VAE is incompatible with Z-Image. Disable ZIMAGE_TINY_VAE"
        )
    if flag("ZIMAGE_TRT_VAE"):
        import torch_tensorrt as trt

        c = pipe.vae.config.latent_channels
        dtype = pipe.vae.dtype
        pipe.vae.decoder = trt.compile(
            pipe.vae.decoder,
            ir="dynamo",
            inputs=[
                trt.Input(
                    min_shape=[1, c, 8, 8],
                    opt_shape=[1, c, 128, 128],
                    max_shape=[1, c, 256, 256],
                    dtype=dtype,
                )
            ],
            enabled_precisions={dtype},
        )
        pipe.vae.disable_tiling()
        return "trt"
    if flag("ZIMAGE_VAE_TILING", "1"):
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        return "tiled"
    pipe.vae.disable_tiling()
    return "native"


class InferenceEngine:
    def __init__(self, mode: ModelMode, default_model: ModelName):
        self.mode = mode
        self.default_model = default_model
        self.options = Settings.read(mode, default_model)
        self.pipelines = {}
        self.metadata = {}
        self.current_model = None
        self.device = "cuda"
        self.dtype = torch.bfloat16
        self.is_ready = False
        self.upscaler = None
        self.calls = 0

    def load_model(self, model_name):
        if model_name in self.pipelines:
            return
        cfg = self.options
        root = MODEL_REPO_MAP[model_name]
        if not Path(root).is_dir():
            raise FileNotFoundError(f"Missing local model {root}. See docs/deploy.md")
        pipe = load_pipeline(model_name, root, cfg, self.dtype)
        adapter = "nf2-dedistill" if model_name == ModelName.NITRO else "none"
        if cfg.lora_path:
            adapter = attach_lora(pipe, cfg.lora_path, cfg.lora_scale)
        quantize_transformer(pipe.transformer, cfg)
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        # Explicit flash_varlen supports padding. Do not remove the attention mask.
        attention = "flash_varlen" if cfg.attention == "flash" else "native"
        pipe.transformer.set_attention_backend(attention)
        if cfg.compile_mode != "off":
            enable_real_rope(pipe.transformer, self.device)
            pipe.transformer.compile_repeated_blocks(mode=cfg.compile_mode)
        vae = setup_vae(pipe)
        precision = (
            "gguf-bf16" if model_name == ModelName.ZIMAGE_TURBO_GGUF else cfg.precision
        )
        device_name = (
            torch.cuda.get_device_name() if self.device == "cuda" else self.device
        )
        self.metadata[model_name] = {
            "X-Precision": precision,
            "X-Compile": cfg.compile_mode,
            "X-Attention": attention,
            "X-Adapter": adapter,
            "X-VAE": vae,
            "X-Model-Id": model_name.value,
            "X-Device": device_name,
        }
        self.pipelines[model_name] = pipe
        self.current_model = model_name
        logger.info("Model loaded: {}", self.metadata[model_name])

    def prepare(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("Z-Image Lab requires a BF16-capable NVIDIA GPU")
        if flag("ZIMAGE_UPSCALER"):
            from app.upscaler import Upscaler

            self.upscaler = Upscaler(device=self.device, dtype=self.dtype)
        models = [self.default_model]
        if self.mode == ModelMode.DUAL:
            models = [ModelName.ZIMAGE_TURBO, ModelName.ZIMAGE]
        for model in models:
            self.load_model(model)
        self.current_model = self.default_model

    def warmup(self):
        self.prepare()
        for model in self.pipelines:
            self.render("A red sailboat on a mountain lake", model, seed=0)
        self.is_ready = True
        logger.info("Warmup complete, ready for generation")

    def switch_model(self, model_name):
        if model_name not in self.pipelines:
            self.pipelines.clear()
            self.metadata.clear()
            self.current_model = None
            self.collect()
            self.load_model(model_name)
        self.current_model = model_name

    def collect(self):
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def render(
        self,
        prompt,
        model_name,
        negative_prompt=None,
        width=1024,
        height=1024,
        steps=None,
        seed=0,
    ):
        started = time.perf_counter()
        if self.mode == ModelMode.DYNAMIC and self.current_model != model_name:
            self.switch_model(model_name)
        pipe = self.pipelines[model_name]
        defaults = MODEL_DEFAULTS[model_name]
        steps = defaults["num_inference_steps"] if steps is None else steps
        if negative_prompt is None and model_name == ModelName.ZIMAGE:
            negative_prompt = DEFAULT_NEGATIVE_PROMPT
        native_w, native_h = width, height
        upscale = self.upscaler is not None and max(width, height) > 1024
        if upscale:
            native_w, native_h = (
                max(64, round(v * 0.75 / 16) * 16) for v in (width, height)
            )
        self._sync()
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start_pipe = time.perf_counter()
        extra = nitro.schedule(pipe, steps) if model_name == ModelName.NITRO else {}
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=native_w,
            height=native_h,
            num_inference_steps=steps,
            guidance_scale=defaults["guidance_scale"],
            generator=torch.Generator(device=self.device).manual_seed(seed),
            **extra,
        ).images[0]
        self._sync()
        pipe_ms = (time.perf_counter() - start_pipe) * 1000
        if image.size != (native_w, native_h):
            raise RuntimeError(f"Unexpected native image size {image.size}")
        if upscale:
            image = self.upscaler.upscale(image.convert("RGB")).resize(
                (width, height), Image.Resampling.LANCZOS
            )
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        data = buffer.getvalue()
        self.calls += 1
        interval = self.options.gc_interval
        if interval and self.calls % interval == 0:
            self.collect()
        headers = dict(self.metadata[model_name])
        if self.device == "cuda":
            headers["X-Peak-VRAM-MiB"] = str(
                round(torch.cuda.max_memory_allocated() / 2**20)
            )
        elapsed = (time.perf_counter() - started) * 1000
        headers.update(
            {
                "X-Model": model_name.value,
                "X-Steps": str(steps),
                "X-Seed": str(seed),
                "X-Native-Size": f"{native_w}x{native_h}",
                "X-Pipeline-Ms": f"{pipe_ms:.3f}",
                "X-Engine-Ms": f"{elapsed:.3f}",
            }
        )
        logger.info(
            "{} {}x{} steps={} pipeline={:.1f}ms engine={:.1f}ms",
            model_name.value,
            width,
            height,
            steps,
            pipe_ms,
            elapsed,
        )
        return Render(data, headers)

    def get_loaded_models(self):
        return [m.value for m in self.pipelines]
