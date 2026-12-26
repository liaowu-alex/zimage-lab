"""Application configuration from environment variables."""

import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv

# Source or editable installs use the project directory. Installed wheels use
# the working directory. Existing environment variables always take priority.
_source = Path(__file__).resolve().parents[1]
PROJECT_ROOT = _source if (_source / "pyproject.toml").is_file() else Path.cwd()
load_dotenv(PROJECT_ROOT / ".env")


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve()


def model_root() -> Path:
    return project_path(os.getenv("ZIMAGE_MODEL_DIR", "").strip() or "models")


def local_file(key: str, default: str = "") -> str:
    raw = os.getenv(key, default).strip()
    return str(project_path(raw)) if raw else ""


class ModelMode(str, Enum):
    SINGLE = "single"
    DUAL = "dual"
    DYNAMIC = "dynamic"


class ModelName(str, Enum):
    ZIMAGE_TURBO = "zimage-turbo"
    ZIMAGE = "zimage"
    NITRO = "nitrofusion2"
    ZIMAGE_TURBO_GGUF = "zimage-turbo-gguf"


def model_paths() -> dict[ModelName, str]:
    root = model_root()
    return {
        model: str(
            root
            / (
                ModelName.ZIMAGE_TURBO.value
                if model == ModelName.ZIMAGE_TURBO_GGUF
                else model.value
            )
        )
        for model in ModelName
    }


MODEL_REPO_MAP = model_paths()

# Model-specific defaults
MODEL_DEFAULTS: dict[str, dict] = {
    ModelName.ZIMAGE_TURBO: {
        "num_inference_steps": 6,
        "guidance_scale": 0.0,
        "cfg_normalization": False,
    },
    ModelName.ZIMAGE: {
        "num_inference_steps": 30,
        "guidance_scale": 4.0,
        "cfg_normalization": False,
    },
    ModelName.NITRO: {"num_inference_steps": 2, "guidance_scale": 0.0},
    # GGUF variant shares the same inference params as turbo
    ModelName.ZIMAGE_TURBO_GGUF: {
        "num_inference_steps": 8,
        "guidance_scale": 0.0,
        "cfg_normalization": False,
    },
}

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, ugly, bad anatomy, watermark, text, logo"
)

# Dimensions must be divisible by 16 (VAE scale factor 8 * 2 = 16)
DIMENSION_MULTIPLE = 16

# Queue capacity (max concurrent waiters)
MAX_QUEUE_SIZE = 5


def get_config() -> dict:
    """Read and validate all configuration from environment variables."""
    mode = os.environ.get("ZIMAGE_MODE", "single").lower()
    if mode not in {m.value for m in ModelMode}:
        raise ValueError(
            f"Invalid ZIMAGE_MODE '{mode}'. Must be one of: "
            f"{[m.value for m in ModelMode]}"
        )

    model = os.environ.get("ZIMAGE_MODEL", "zimage-turbo").lower()
    if model not in {m.value for m in ModelName}:
        raise ValueError(
            f"Invalid ZIMAGE_MODEL '{model}'. Must be one of: "
            f"{[m.value for m in ModelName]}"
        )

    host = os.environ.get("ZIMAGE_HOST", "127.0.0.1")
    port = int(os.environ.get("ZIMAGE_PORT", "2028"))

    # HuggingFace mirror endpoint (e.g. corporate proxy)
    hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint

    return {
        "mode": ModelMode(mode),
        "default_model": ModelName(model),
        "host": host,
        "port": port,
        "hf_endpoint": hf_endpoint,
        "gguf_model_path": local_file("ZIMAGE_GGUF_MODEL"),
        # stable-diffusion.cpp (native GGUF) config
        "sdcpp_diffusion_model": local_file("SDCPP_DIFFUSION_MODEL"),
        "sdcpp_llm_path": local_file("SDCPP_LLM_PATH"),
        "sdcpp_vae_path": local_file("SDCPP_VAE_PATH"),
        "api_key": os.environ.get("ZIMAGE_API_KEY", "").strip(),
    }
