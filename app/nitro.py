"""Optional NitroFusion2 inference, following github.com/ChenDarYen/NitroFusion2."""

from pathlib import Path

from app.config import MODEL_REPO_MAP, ModelName

SCHEDULE = {
    1: (3.0, (0.0,)),
    2: (6.0, (0.5, 0.0)),
    3: (8.0, (0.5, 0.6, 0.0)),
    4: (9.0, (0.5, 0.6, 0.7, 0.0)),
}
ADAPTER = "nf2-dedistill-lora.safetensors"


def load_nitro(dtype):
    from diffusers import ZImagePipeline, ZImageTransformer2DModel

    root = Path(MODEL_REPO_MAP[ModelName.NITRO])
    if not (root / ADAPTER).is_file():
        raise FileNotFoundError(
            f"Missing NitroFusion2 de-distillation adapter: {root / ADAPTER}"
        )
    transformer = ZImageTransformer2DModel.from_pretrained(
        str(root), subfolder="transformer", torch_dtype=dtype, local_files_only=True
    )
    pipe = ZImagePipeline.from_pretrained(
        MODEL_REPO_MAP[ModelName.ZIMAGE_TURBO],
        transformer=transformer,
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipe.load_lora_weights(
        str(root), weight_name=ADAPTER, adapter_name="dedistill", local_files_only=True
    )
    return pipe


def schedule(pipe, steps):
    """Set the initial scale on *every* request, even after an interrupted run."""
    shift, scales = SCHEDULE[steps]
    pipe.scheduler = type(pipe.scheduler).from_config(
        pipe.scheduler.config, shift=shift
    )
    pipe.set_adapters("dedistill", scales[0])

    def advance(pipeline, index, timestep, tensors):
        if index + 1 < steps:
            pipeline.set_adapters("dedistill", scales[index + 1])
        return tensors

    return {
        "sigmas": [1 - i / steps for i in range(steps)],
        "callback_on_step_end": advance,
    }
