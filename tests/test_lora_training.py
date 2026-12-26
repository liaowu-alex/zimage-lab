"""Dataset, adapter and optional pinned upstream training tests."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from scripts import train_lora


def test_preview_does_not_require_weights_or_write_output(tmp_path, capsys):
    data = tmp_path / "style"
    data.mkdir()
    Image.new("RGB", (80, 96)).save(data / "one.png")
    output = tmp_path / "out"
    prompt = "book cover in the style of alexink"
    train_lora.main(["--data", str(data), "--output", str(output), "--prompt", prompt])
    lines = capsys.readouterr().out.splitlines()
    assert "Below target size: 1" in lines[0]
    command = shlex.split(lines[1])
    assert f"--instance_prompt={prompt}" in command
    assert "--mixed_precision=bf16" in command
    assert "--push_to_hub" not in command
    assert not output.exists()


def test_folder_must_only_contain_valid_stills(tmp_path):
    with pytest.raises(ValueError, match="No training"):
        train_lora.check_images(tmp_path, 512)
    (tmp_path / "broken.png").write_bytes(b"broken")
    with pytest.raises(OSError):
        train_lora.check_images(tmp_path, 512)
    (tmp_path / "a.txt").write_text("caption")
    with pytest.raises(ValueError, match="standalone"):
        train_lora.check_images(tmp_path, 512)


def test_refuse_reusing_output_directory(tmp_path):
    data = tmp_path / "style"
    data.mkdir()
    Image.new("RGB", (80, 96)).save(data / "one.png")
    with pytest.raises(SystemExit):
        train_lora.main(
            [
                "--data",
                str(data),
                "--prompt",
                "style",
                "--output",
                str(tmp_path),
                "--run",
            ]
        )


def test_unexpected_trainer_is_not_used(tmp_path):
    trainer = tmp_path / "trainer.py"
    trainer.write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="pinned Diffusers"):
        train_lora.check_inputs(tmp_path, trainer)


def test_invalid_or_unchanged_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    path = tmp_path / "adapter.safetensors"
    a, b = "transformer.layer.lora_A.weight", "transformer.layer.lora_B.weight"
    for tensors, match in [
        ({a: torch.ones(1, 2)}, "paired"),
        ({a: torch.ones(1, 2), b: torch.zeros(2, 1)}, "No update"),
        ({a: torch.ones(1, 2), b: torch.full((2, 1), float("nan"))}, "Non-finite"),
    ]:
        safetensors.save_file(tensors, str(path))
        with pytest.raises(ValueError, match=match):
            train_lora.check_adapter(path)


@pytest.mark.skipif(
    not os.getenv("ZIMAGE_TEST_TRAINER"),
    reason="Set ZIMAGE_TEST_TRAINER for upstream CPU smoke test.",
)
def test_one_step_tiny_random_zimage_and_reload(tmp_path, capsys, tiny_zimage):
    """Train real tiny random modules offline. No production model or quality claim."""
    import torch

    from app.accelerate import attach_lora

    pipe = tiny_zimage
    trainer = Path(os.environ["ZIMAGE_TEST_TRAINER"]).resolve()
    model, data, output = tmp_path / "base", tmp_path / "data", tmp_path / "out"
    data.mkdir()
    Image.new("RGB", (32, 32), "blue").save(data / "one.png")
    pipe.save_pretrained(model)
    train_lora.check_inputs(model, trainer)
    train_lora.main(
        [
            "--model",
            str(model),
            "--data",
            str(data),
            "--prompt",
            "a",
            "--output",
            str(output),
            "--trainer",
            str(trainer),
            "--steps",
            "1",
            "--resolution",
            "32",
            "--rank",
            "2",
        ]
    )
    command = shlex.split(capsys.readouterr().out.splitlines()[1])
    command[command.index("--mixed_precision=bf16")] = "--mixed_precision=no"
    subprocess.run(command, check=True, timeout=180)
    train_lora.check_adapter(output / train_lora.WEIGHTS)

    def predict():
        return pipe(
            prompt="a",
            width=32,
            height=32,
            max_sequence_length=16,
            guidance_scale=0,
            num_inference_steps=3,
            generator=torch.Generator(device="cpu").manual_seed(7),
            output_type="latent",
        ).images

    baseline = predict()
    tag = attach_lora(pipe, output / train_lora.WEIGHTS, 0.8)
    assert tag.endswith("@0.8")
    assert "style" in pipe.transformer.peft_config
    adapted = predict()
    assert torch.isfinite(adapted).all()
    assert not torch.equal(baseline, adapted)
