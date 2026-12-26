"""One explicit inference configuration per server. Never route weights by client path."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

from app.config import ModelMode, ModelName, local_file


def flag(key, default="0"):
    raw = os.getenv(key, default).strip().lower()
    if raw in {"1", "on", "yes", "true"}:
        return True
    if raw in {"", "0", "off", "no", "false"}:
        return False
    raise ValueError(f"Unsupported {key}={raw!r}")


def _choice(key, default, values):
    raw = os.getenv(key, default).strip().lower()
    if raw not in values:
        raise ValueError(f"{key} must be one of {sorted(values)}")
    return raw


@dataclass(frozen=True)
class Settings:
    precision: str
    fp8_file: str
    gguf_file: str
    compile_mode: str
    attention: str
    lora_path: str
    lora_scale: float
    gc_interval: int

    @classmethod
    def read(cls, mode: ModelMode, model: ModelName):
        precision = _choice(
            "ZIMAGE_PRECISION", "auto", {"auto", "bf16", "fp8", "fp8-dynamic"}
        )
        attn = _choice("ZIMAGE_ATTENTION", "auto", {"auto", "sdpa", "flash"})
        compile_mode = os.getenv("ZIMAGE_TORCH_COMPILE", "0").strip().lower()
        aliases = {
            "1": "default",
            "true": "default",
            "yes": "default",
            "reduce": "reduce-overhead",
            "autotune": "max-autotune",
        }
        compile_mode = aliases.get(compile_mode, compile_mode)
        if compile_mode in {"0", "", "false", "off", "no"}:
            compile_mode = "off"
        if compile_mode not in {"off", "default", "max-autotune", "reduce-overhead"}:
            raise ValueError("Invalid ZIMAGE_TORCH_COMPILE")
        gc_interval = int(os.getenv("ZIMAGE_GC_INTERVAL", "0"))
        if gc_interval < 0:
            raise ValueError("ZIMAGE_GC_INTERVAL cannot be negative")
        scale = float(os.getenv("ZIMAGE_LORA_SCALE", "1.0"))
        if not math.isfinite(scale) or not 0 < scale <= 2:
            raise ValueError("ZIMAGE_LORA_SCALE must be in (0, 2]")
        adapter = local_file("ZIMAGE_LORA_PATH")
        fp8 = local_file("ZIMAGE_FP8_MODEL")
        gguf = local_file("ZIMAGE_GGUF_MODEL")
        special = model in (ModelName.NITRO, ModelName.ZIMAGE_TURBO_GGUF)
        if mode != ModelMode.SINGLE and (
            special or adapter or precision.startswith("fp8")
        ):
            raise ValueError(
                "GGUF, NitroFusion2, custom LoRA and explicit FP8 require single mode"
            )
        if adapter and (
            special
            or Path(adapter).suffix != ".safetensors"
            or not Path(adapter).is_file()
        ):
            raise ValueError(
                "LoRA requires a local .safetensors file and its matching Base or Turbo model"
            )
        if model == ModelName.ZIMAGE_TURBO_GGUF and not (
            gguf.endswith(".gguf") and Path(gguf).is_file()
        ):
            raise ValueError("Set ZIMAGE_GGUF_MODEL to a local GGUF transformer")
        if special and compile_mode != "off":
            raise ValueError(
                "Use ZIMAGE_TORCH_COMPILE=0 with the GGUF and NitroFusion2 backends"
            )
        if precision.startswith("fp8") and (special or adapter):
            raise ValueError("Run LoRA, GGUF and NitroFusion2 separately from FP8")
        if precision == "fp8" and (
            model != ModelName.ZIMAGE_TURBO or not Path(fp8).is_file()
        ):
            raise ValueError(
                "fp8 expects a local Turbo FP8 checkpoint. Use fp8-dynamic for standard weights"
            )
        if precision == "auto":
            precision = (
                "fp8"
                if mode == ModelMode.SINGLE
                and model == ModelName.ZIMAGE_TURBO
                and not adapter
                and Path(fp8).is_file()
                else "bf16"
            )
        return cls(
            precision, fp8, gguf, compile_mode, attn, adapter, scale, gc_interval
        )
