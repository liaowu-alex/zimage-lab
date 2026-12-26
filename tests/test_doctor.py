"""Doctor checks metadata and file layouts without loading model tensors."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

from app import doctor


def put(path, data="{}"):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(data, encoding="utf-8")


def layout(base):
    put(base / "model_index.json", '{"_class_name":"ZImagePipeline"}')
    for name in (
        "scheduler/scheduler_config.json",
        "tokenizer/tokenizer_config.json",
        "tokenizer/tokenizer.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors",
    ):
        put(base / name)


@pytest.fixture
def installation(tmp_path, monkeypatch):
    for key in os.environ.copy():
        if key.startswith(("ZIMAGE_", "SDCPP_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("ZIMAGE_API_KEY", "never-echo-this-key")
    packages = {name: version or "1.0" for name, version in doctor.CORE.items()}
    packages["torch"] = "2.11.0+cu128"

    def installed(name):
        if name not in packages:
            raise doctor.metadata.PackageNotFoundError(name)
        return packages[name]

    monkeypatch.setattr(doctor.metadata, "version", installed)
    monkeypatch.setattr(doctor, "_gpu", lambda fp8: None)
    layout(tmp_path / "zimage-turbo")
    return packages


def test_default_and_server_dependencies(installation, capsys):
    assert doctor.main([]) == 0
    assert doctor.main(["--serve"]) == 1
    out = capsys.readouterr().out
    assert "fastapi" in out and "uvicorn" in out
    assert "never-echo-this-key" not in out
    installation.update(fastapi="1", uvicorn="1", pydantic="2")
    assert doctor.main(["--serve"]) == 0


def test_missing_shard_and_bad_index(installation, tmp_path, capsys):
    folder = tmp_path / "zimage-turbo/transformer"
    (folder / "diffusion_pytorch_model.safetensors").unlink()
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    put(index, json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
    put(folder / "a.safetensors")
    assert doctor.main([]) == 1
    assert "b.safetensors" in capsys.readouterr().out
    put(folder / "b.safetensors")
    assert doctor.main([]) == 0
    for bad in (
        "invalid",
        "{}",
        '{"weight_map":{"a":"../a.safetensors"}}',
        '{"weight_map":{"a":[]}}',
    ):
        put(index, bad)
        assert doctor.main([]) == 1


def test_base_override_uses_directory(installation, tmp_path, monkeypatch):
    monkeypatch.setenv("ZIMAGE_MODEL", "zimage")
    assert doctor.main([]) == 1
    assert doctor.main(["--model", "zimage-turbo"]) == 0
    layout(tmp_path / "zimage")
    assert doctor.main([]) == 0


def test_nitro_replaces_turbo_transformer(installation, tmp_path):
    (tmp_path / "zimage-turbo/transformer/diffusion_pytorch_model.safetensors").unlink()
    put(tmp_path / "nitrofusion2/transformer/config.json")
    put(tmp_path / "nitrofusion2/transformer/diffusion_pytorch_model.safetensors")
    installation["peft"] = "0.18.1"
    assert doctor.main(["--model", "nitrofusion2"]) == 1
    put(tmp_path / "nitrofusion2/nf2-dedistill-lora.safetensors")
    assert doctor.main(["--model", "nitrofusion2"]) == 0


def test_optional_precision_and_gguf(installation, tmp_path, monkeypatch):
    monkeypatch.setenv("ZIMAGE_PRECISION", "fp8-dynamic")
    assert doctor.main([]) == 1
    installation["torchao"] = "0.17.0+cu128"
    assert doctor.main([]) == 0
    monkeypatch.setenv("ZIMAGE_PRECISION", "bf16")
    monkeypatch.setenv("ZIMAGE_GGUF_MODEL", str(tmp_path / "weights.gguf"))
    installation["gguf"] = "1"
    assert doctor.main(["--model", "zimage-turbo-gguf"]) == 1
    put(tmp_path / "weights.gguf")
    assert doctor.main(["--model", "zimage-turbo-gguf"]) == 0
    installation["diffusers"] = "0.35.0"
    assert doctor.main([]) == 1


def test_gpu_check(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.8")),
    )
    assert "CUDA" in doctor._gpu(False)
    cuda.is_available = lambda: True
    cuda.is_bf16_supported = lambda **kwargs: False
    assert "BF16" in doctor._gpu(False)
    cuda.is_bf16_supported = lambda **kwargs: True
    cuda.get_device_name = lambda: "Test card"
    cuda.get_device_capability = lambda: (8, 6)
    assert doctor._gpu(False) is None
    assert "8.9" in doctor._gpu(True)
