"""Validate local style images, then optionally launch Diffusers' Z-Image Base trainer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

from PIL import Image

# Official examples/dreambooth/train_dreambooth_lora_z_image.py, tag v0.38.0.
TRAINER_SHA256 = "cbd6d4f46708ed5c517af8a3586e2d8dd4c78e0aecb080df1601f77cb5ed5104"
WEIGHTS = "pytorch_lora_weights.safetensors"


def check_images(folder: Path, resolution: int) -> tuple[int, int]:
    """The upstream folder loader opens *every* entry as an image."""
    if not folder.is_dir():
        raise ValueError(f"Missing training image directory: {folder}")
    count = undersized = 0
    for path in sorted(folder.iterdir()):
        if (
            path.is_symlink()
            or not path.is_file()
            or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}
        ):
            raise ValueError(
                f"Keep only standalone training images in this directory: {path}"
            )
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as image:
            if getattr(image, "is_animated", False):
                raise ValueError(f"Use a still image: {path}")
            image.load()
            undersized += min(image.size) < resolution
        count += 1
    if not count:
        raise ValueError("No training images found.")
    return count, undersized


def check_inputs(model: Path, trainer: Path) -> None:
    if hashlib.sha256(trainer.read_bytes()).hexdigest() != TRAINER_SHA256:
        raise ValueError(
            "Trainer differs from the pinned Diffusers v0.38.0 example. See docs/lora.md."
        )
    index = json.loads((model / "model_index.json").read_text("utf-8"))
    scheduler = json.loads(
        (model / "scheduler/scheduler_config.json").read_text("utf-8")
    )
    # The official Base and Turbo checkpoints share a pipeline class, but not the scheduler shift.
    if index.get("_class_name") != "ZImagePipeline" or scheduler.get("shift") != 6.0:
        raise ValueError(
            "Expected the official Tongyi-MAI/Z-Image Base layout (shift 6). Check --model."
        )
    for component in ("transformer", "vae", "text_encoder"):
        if not any((model / component).glob("*.safetensors")):
            raise ValueError(f"Missing local {component} weights under {model}")
    if not (model / "tokenizer/tokenizer_config.json").is_file():
        raise ValueError(f"Missing tokenizer under {model}")


def check_adapter(path: Path) -> None:
    """Catch missing, incompatible, non-finite or unchanged training results."""
    import torch
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        layers = {
            key.removesuffix(".lora_A.weight")
            for key in keys
            if key.endswith(".lora_A.weight")
        }
        expected = {
            f"{layer}.lora_{part}.weight" for layer in layers for part in ("A", "B")
        }
        if (
            not layers
            or expected != keys
            or any(not layer.startswith("transformer.") for layer in layers)
        ):
            raise ValueError(
                f"Expected paired Diffusers transformer LoRA tensors in {path}"
            )
        changed = False
        for key in keys:
            tensor = weights.get_tensor(key)
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite LoRA tensor: {key}")
            if key.endswith(".lora_B.weight") and torch.count_nonzero(tensor).item():
                changed = True
        if not changed:
            raise ValueError("All LoRA B tensors remain zero. No update detected.")


def build_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "-I",
        str(args.trainer),
        f"--pretrained_model_name_or_path={args.model.resolve()}",
        f"--instance_data_dir={args.data.resolve()}",
        f"--output_dir={args.output.resolve()}",
        f"--instance_prompt={args.prompt.strip()}",
        f"--resolution={args.resolution}",
        f"--max_train_steps={args.steps}",
        f"--rank={args.rank}",
        f"--lora_alpha={args.rank}",
        f"--learning_rate={args.lr}",
        f"--seed={args.seed}",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--gradient_checkpointing",
        "--cache_latents",
        "--offload",
        "--mixed_precision=bf16",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        "--optimizer=adamW",
        "--report_to=tensorboard",
        "--skip_final_inference",
    ]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("datasets/style"))
    parser.add_argument("--model", type=Path, default=Path("models/zimage"))
    parser.add_argument("--output", type=Path, default=Path("adapters/style"))
    parser.add_argument(
        "--trainer",
        type=Path,
        default=Path(sys.prefix) / "train_dreambooth_lora_z_image.py",
    )
    parser.add_argument(
        "--prompt", required=True, help="One shared trigger phrase for this style."
    )
    parser.add_argument("--resolution", type=int, default=768)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually start one training process on CUDA.",
    )
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("Provide a non-empty --prompt.")
    if args.resolution < 16 or args.resolution % 16:
        parser.error("--resolution must be a positive multiple of 16.")
    if min(args.rank, args.steps) <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Specify positive rank, steps and finite learning rate.")
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must fit in an unsigned 32-bit integer.")
    try:
        count, small = check_images(args.data, args.resolution)
        for source in (args.data, args.model):
            if args.output.resolve().is_relative_to(source.resolve()):
                raise ValueError(f"Choose an output outside {source}.")
        if args.output.exists():
            raise ValueError(
                f"Output already exists. Select a fresh --output path: {args.output}"
            )
        command = build_command(args)
        print(f"Images checked: {count}. Below target size: {small}.")
        print(shlex.join(command), flush=True)
        if not args.run:
            print("Preview only. Model, trainer and CUDA checks run with --run.")
            return
        check_inputs(args.model, args.trainer)
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise ValueError("Training requires an NVIDIA GPU with BF16 support.")
        args.output.mkdir(parents=True)
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            WANDB_MODE="disabled",
        )
        subprocess.run(command, check=True, env=env)
        weights = args.output / WEIGHTS
        check_adapter(weights)
        print(f"Verified: {weights}")
    except (OSError, ImportError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        parser.exit(
            1,
            f"Training failed (exit {exc.returncode}). Check the trainer log above.\n",
        )


if __name__ == "__main__":
    main()
