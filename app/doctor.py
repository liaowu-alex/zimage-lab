"""Read-only installation and model layout diagnostics. Never instantiate a pipeline."""

import argparse
import json
import os
import sys
from importlib import metadata
from pathlib import Path

CORE = {
    "torch": "2.11.0",
    "diffusers": "0.38.0",
    "transformers": "4.57.6",
    "accelerate": "",
    "pillow": "",
    "safetensors": "",
    "numpy": "",
    "loguru": "",
    "python-dotenv": "",
    "jinja2": "",
    "sentencepiece": "",
    "huggingface-hub": "",
}


def _dependencies(required):
    installed, errors = [], []
    for name, expected in required.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"未安装 {name}")
            continue
        if expected and actual.split("+")[0] != expected:
            errors.append(f"{name} 应为 {expected}，当前为 {actual}")
        else:
            installed.append(f"{name} {actual}" if expected else name)
    print("已安装", "、".join(installed) or "无")
    return errors


def _gpu(fp8):
    try:
        import torch

        if not torch.cuda.is_available() or not torch.version.cuda:
            return "未检测到 NVIDIA CUDA，请检查驱动、显卡及 PyTorch CUDA 版本"
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            return "当前 GPU 不支持原生 BF16"
        if fp8 and torch.cuda.get_device_capability() < (8, 9):
            return "FP8 需要计算能力 8.9 或以上"
        print(f"GPU  {torch.cuda.get_device_name()} · CUDA {torch.version.cuda} · BF16")
    except (
        ImportError,
        OSError,
        RuntimeError,
        AttributeError,
        AssertionError,
        TypeError,
    ) as exc:
        return f"PyTorch 或 CUDA 初始化失败（{type(exc).__name__}）"
    return None


def _file(path):
    return path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK)


def _json(path):
    if not _file(path):
        raise ValueError(f"缺失、为空或不可读 {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(f"JSON 无效 {path}") from None
    if not isinstance(data, dict):
        raise TypeError(f"配置格式无效 {path}")
    return data


def _weights(directory, stem):
    _json(directory / "config.json")
    filename = f"{stem}.safetensors"
    index = directory / (filename + ".index.json")
    if not index.exists():
        if not _file(directory / filename):
            raise ValueError(f"缺失权重或分片索引 {directory / filename}")
        return
    mapping = _json(index).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"分片索引没有有效的 weight_map {index}")
    if not all(isinstance(n, str) for n in mapping.values()):
        raise ValueError(f"分片索引文件名无效 {index}")
    for name in sorted(set(mapping.values())):
        if not name or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"分片索引文件名无效 {index}")
        if not _file(directory / name):
            raise ValueError(f"缺失或空分片 {directory / name}")


def _layout(root, model):
    from .nitro import ADAPTER

    turbo = model in ("nitrofusion2", "zimage-turbo-gguf")
    base = root / ("zimage-turbo" if turbo else model)
    if _json(base / "model_index.json").get("_class_name") != "ZImagePipeline":
        raise ValueError(f"请检查管线类型 {base / 'model_index.json'}")
    _json(base / "scheduler/scheduler_config.json")
    tokenizer = base / "tokenizer"
    _json(tokenizer / "tokenizer_config.json")
    if not (
        _file(tokenizer / "tokenizer.json")
        or (_file(tokenizer / "vocab.json") and _file(tokenizer / "merges.txt"))
    ):
        raise ValueError(f"缺失分词器文件 {tokenizer}")
    _weights(base / "text_encoder", "model")
    _weights(base / "vae", "diffusion_pytorch_model")
    if model == "zimage-turbo-gguf":
        _json(base / "transformer/config.json")
    else:
        _weights(root / model / "transformer", "diffusion_pytorch_model")
    if model == "nitrofusion2" and not _file(root / model / ADAPTER):
        raise ValueError(f"缺失 NitroFusion2 适配器 {root / model / ADAPTER}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="zimage doctor",
        description="检查 Python、CUDA 和本地模型，不下载或加载权重",
    )
    parser.add_argument(
        "--model",
        choices=("zimage-turbo", "zimage", "nitrofusion2", "zimage-turbo-gguf"),
    )
    parser.add_argument("--serve", action="store_true", help="同时检查 API 服务依赖")
    args = parser.parse_args(argv)
    print(f"Python {sys.version.split()[0]}  {sys.executable}")
    errors = [] if sys.version_info >= (3, 11) else ["需要 Python 3.11 或更高版本"]
    required = CORE.copy()
    if args.serve:
        required.update(fastapi="", uvicorn="", pydantic="")
    fp8 = False
    try:
        from .config import ModelMode, ModelName, local_file, model_root
        from .options import Settings, flag

        model = ModelName(
            args.model or os.getenv("ZIMAGE_MODEL", "zimage-turbo").lower()
        )
        mode = (
            ModelMode(os.getenv("ZIMAGE_MODE", "single").lower())
            if args.serve
            else ModelMode.SINGLE
        )
        root = model_root()
        print(f"模型  {model.value}  {root}")
        settings = Settings.read(mode, model)
        fp8 = settings.precision.startswith("fp8")
        if fp8:
            required["torchao"] = "0.17.0"
        if settings.attention == "flash":
            required["flash-attn"] = ""
        if model == ModelName.NITRO or settings.lora_path:
            required["peft"] = "0.18.1"
        if model == ModelName.ZIMAGE_TURBO_GGUF:
            required["gguf"] = ""
        if flag("ZIMAGE_TINY_VAE"):
            errors.append("Z-Image 不支持旧版 Tiny VAE，请设置 ZIMAGE_TINY_VAE=0")
        if flag("ZIMAGE_TRT_VAE"):
            required["torch-tensorrt"] = ""
        files = [
            settings.lora_path,
            settings.fp8_file if settings.precision == "fp8" else "",
            settings.gguf_file if model == ModelName.ZIMAGE_TURBO_GGUF else "",
        ]
        if flag("ZIMAGE_UPSCALER"):
            files.append(root / "upscaler/RealESRGAN_x2plus.pth")
        if args.serve:
            cpp = [
                local_file(key)
                for key in ("SDCPP_DIFFUSION_MODEL", "SDCPP_LLM_PATH", "SDCPP_VAE_PATH")
            ]
            if any(cpp):
                required["stable-diffusion-cpp-python"] = ""
                if not all(cpp):
                    errors.append("请同时配置 SDCPP 的扩散模型、文本编码器和 VAE")
                files.extend(cpp)
        for path in files:
            if path and not _file(Path(path)):
                errors.append(f"缺失、为空或不可读 {path}")
        models = (
            ("zimage-turbo", "zimage") if mode == ModelMode.DUAL else (model.value,)
        )
        for name in models:
            _layout(root, name)
        print("已检查模型目录、配置和权重文件（未加载权重）")
    except ImportError:
        errors.append("无法导入配置模块，请检查安装")
    except (TypeError, ValueError, OSError) as exc:
        errors.append(f"模型或配置检查失败 {exc}")
    errors.extend(_dependencies(required))
    gpu_error = _gpu(fp8)
    if gpu_error:
        errors.append(gpu_error)
    for error in errors:
        print(f"[失败] {error}")
    if not errors:
        print("启动前检查通过。实际显存、画质和耗时需用真实请求验证。")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
