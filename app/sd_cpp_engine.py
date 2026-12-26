"""Wrapper around stable-diffusion-cpp-python for Z-Image GGUF inference."""

import io
import threading

from loguru import logger
from PIL import Image


class SdCppEngine:
    """Manages stable-diffusion.cpp inference for Z-Image GGUF models.

    All inference runs on a single OS thread (``_inference_executor``) to
    avoid CUDA context issues.  The caller is responsible for serializing
    calls via the executor.
    """

    def __init__(
        self,
        diffusion_model_path: str,
        llm_path: str,
        vae_path: str,
        offload_params_to_cpu: bool = False,
        diffusion_flash_attn: bool = True,
    ) -> None:
        self.diffusion_model_path = diffusion_model_path
        self.llm_path = llm_path
        self.vae_path = vae_path
        self._ready = False
        self._lock = threading.Lock()
        self._sd: object | None = None

        logger.info("[sdcpp] Initializing stable-diffusion.cpp engine ...")
        logger.info(f"[sdcpp]   diffusion_model: {diffusion_model_path}")
        logger.info(f"[sdcpp]   llm (text enc):  {llm_path}")
        logger.info(f"[sdcpp]   vae:             {vae_path}")

        try:
            from stable_diffusion_cpp import StableDiffusion

            self._sd = StableDiffusion(
                diffusion_model_path=diffusion_model_path,
                llm_path=llm_path,
                vae_path=vae_path,
                offload_params_to_cpu=offload_params_to_cpu,
                diffusion_flash_attn=diffusion_flash_attn,
            )
            logger.info("[sdcpp] Model loaded successfully.")
        except ImportError:
            raise RuntimeError(
                "[sdcpp] stable-diffusion-cpp-python package not installed. "
                "Install stable-diffusion-cpp-python with CUDA support to use /generate-gguf."
            )

    # ── public API ──────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._ready

    def warmup(
        self, prompt: str = "a cat", height: int = 512, width: int = 512
    ) -> None:
        """Run a single inference to warm up kernels."""
        logger.info("[sdcpp] Running warmup inference ...")
        try:
            _ = self.generate(prompt=prompt, height=height, width=width)
            self._ready = True
            logger.info("[sdcpp] Warmup complete.")
        except Exception as exc:
            logger.error(f"[sdcpp] Warmup failed: {exc}")
            raise

    def generate(
        self,
        prompt: str,
        height: int = 1024,
        width: int = 1024,
        cfg_scale: float = 1.0,
        sample_steps: int = 8,
        seed: int = 0,
    ) -> bytes:
        """Generate an image and return PNG bytes.

        This method is NOT thread-safe.  The caller must ensure serial
        execution (e.g. via a single-thread executor or lock).
        """
        if self._sd is None:
            raise RuntimeError("Model not loaded")

        logger.info(
            f"[sdcpp] Generating: {width}x{height}, "
            f"steps={sample_steps}, cfg={cfg_scale}"
        )

        images = self._sd.generate_image(
            prompt=prompt,
            height=height,
            width=width,
            cfg_scale=cfg_scale,
            sample_method="euler",
            sample_steps=sample_steps,
            seed=seed,
        )

        # images is a list of PIL.Image
        img: Image.Image = images[0]

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def unload(self) -> None:
        """Release model resources."""
        if self._sd is not None:
            del self._sd
            self._sd = None
            self._ready = False
            logger.info("[sdcpp] Model unloaded.")
