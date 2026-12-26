import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from app import config
from zimage.__main__ import main


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in os.environ.copy():
        if key.startswith("ZIMAGE_"):
            monkeypatch.delenv(key)


def test_bare_help_without_installed_packages():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "zimage", "--help"],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    for name in (
        "doctor",
        "serve",
        "generate",
        "train",
        "benchmark",
        "compare",
        "experiment",
        "stress",
    ):
        assert name in result.stdout


def test_weight_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    assert config.model_root() == tmp_path / "models"
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", "weights")
    assert config.model_paths()[config.ModelName.ZIMAGE_TURBO_GGUF] == str(
        tmp_path / "weights/zimage-turbo"
    )
    monkeypatch.setenv("ZIMAGE_LORA_PATH", "adapters/ink.safetensors")
    assert config.local_file("ZIMAGE_LORA_PATH") == str(
        tmp_path / "adapters/ink.safetensors"
    )
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", str(tmp_path))
    assert config.model_paths()[config.ModelName.ZIMAGE] == str(tmp_path / "zimage")


@pytest.mark.parametrize(
    "extra",
    [
        ["--prompt", " "],
        ["--width", "80", "--height", "73"],
        ["--steps", "0"],
        ["--seed", "-1"],
        ["--model", "nitrofusion2", "--steps", "5"],
        ["--scale", "1.5"],
    ],
)
def test_bad_args_before_loading(extra):
    with pytest.raises(SystemExit) as caught:
        main(["generate", "--prompt", "a", *extra])
    assert caught.value.code == 2


def test_no_server_or_warmup(tmp_path, monkeypatch, tiny_zimage):
    import torch

    from app.inference import InferenceEngine

    root = tmp_path / "base"
    tiny_zimage.save_pretrained(root)
    monkeypatch.setitem(config.MODEL_REPO_MAP, config.ModelName.ZIMAGE, str(root))
    monkeypatch.setenv("ZIMAGE_API_KEY", "not-part-of-results")
    loads = []

    def cpu_prepare(self):
        torch.set_num_threads(1)
        self.device = "cpu"
        self.dtype = torch.float32
        self.load_model(self.default_model)
        loads.append(self)

    monkeypatch.setattr(InferenceEngine, "prepare", cpu_prepare)
    monkeypatch.setattr(
        InferenceEngine, "warmup", lambda _: pytest.fail("extra warmup")
    )
    path = tmp_path / "images/cover.png"
    args = [
        "generate",
        "--model",
        "zimage",
        "--prompt",
        "a",
        "--steps",
        "2",
        "--width",
        "64",
        "--height",
        "64",
        "--seed",
        "0",
        "--output",
        str(path),
    ]
    main(args)
    with Image.open(path) as image:
        assert (image.format, image.size) == ("PNG", (64, 64))
        image.verify()
    text = path.with_suffix(".json").read_text()
    assert "not-part-of-results" not in text
    record = json.loads(text)
    assert record["seed"] == 0 and record["steps"] == 2 and record["prompt"] == "a"
    assert record["metrics"]["X-VAE"] == "tiled"
    assert record["metrics"]["X-Native-Size"] == "64x64"
    with pytest.raises(SystemExit):
        main(args)
    assert len(loads) == 1 and loads[0].calls == 1
    assert "ZIMAGE_MODEL" not in os.environ


def test_api_single_worker(monkeypatch):
    import uvicorn

    calls = []
    monkeypatch.setenv("ZIMAGE_MODEL", "zimage-turbo")
    monkeypatch.setattr(
        uvicorn,
        "run",
        lambda *a, **kw: calls.append(
            (a, kw, os.getenv("ZIMAGE_MODEL"), os.getenv("ZIMAGE_LORA_PATH"))
        ),
    )
    main(
        [
            "serve",
            "--model",
            "zimage",
            "--port",
            "8080",
            "--lora",
            "adapters/a.safetensors",
            "--scale",
            "0.8",
        ]
    )
    assert calls == [
        (
            ("app.main:app",),
            {"host": "127.0.0.1", "port": 8080, "workers": 1},
            "zimage",
            "adapters/a.safetensors",
        )
    ]
    assert os.environ["ZIMAGE_MODEL"] == "zimage-turbo"
    assert "ZIMAGE_LORA_PATH" not in os.environ


def test_training_uses_configured_root(monkeypatch, tmp_path):
    from scripts import train_lora

    calls = []
    monkeypatch.setattr(train_lora, "main", lambda argv: calls.append(argv))
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", str(tmp_path))
    main(["train", "--prompt", "ink"])
    main(["train", "--prompt", "ink", "--model", "alternate"])
    assert calls[0][-2:] == ["--model", str(tmp_path / "zimage")]
    assert calls[1][-2:] == ["--model", "alternate"]


@pytest.mark.asyncio
async def test_stress_collects_png_status():
    import httpx

    from scripts.stress_test import send_request

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, content=b"png bytes")
    )
    async with httpx.AsyncClient(transport=transport) as client:
        result = await send_request(client, "http://test/generate", 1, "a", 64, 64)
    assert result["status"] == 200 and result["size"] == 9
