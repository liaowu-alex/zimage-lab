# 从本地权重到第一张图

[项目首页](../README.md) · [API 参数](../使用文档.md) · [验证范围](verification.md)

## 1. 准备 Python 环境

推荐 Linux、Python 3.11 或 3.12 和支持原生 BF16 的 NVIDIA GPU。先运行 `nvidia-smi` 确认驱动能识别显卡。以下以 CUDA 12.8 版 PyTorch 为例，其他环境请对照 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。Mac 可检查数据、预览评测计划、做微型 CPU 测试。正式推理与训练走 CUDA。

在项目根目录执行，之后每个新终端先执行 `source .venv/bin/activate`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -m pip check
python -m zimage --help
```

基础安装支持本地单图生成。按需加装 `.[serve]` 提供 API、`.[bench]` 跑评测客户端、`.[train]` 训练或 `.[lora]` 加载适配器。完整依赖见 [pyproject.toml](../pyproject.toml)。安装后也能直接使用 `zimage` 命令。

## 2. 选择一个模型

第一次使用建议准备 [Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)。如果已经有完整的 Diffusers 权重，可直接指定根目录。推理只加载本地文件。

```bash
hf download Tongyi-MAI/Z-Image-Turbo --local-dir models/zimage-turbo
python -m zimage doctor
```

若权重存放在 `/data/models/zimage-turbo`，在同一个终端设置 `export ZIMAGE_MODEL_DIR=/data/models`。目录结构如下，第一张图只需第一行。

```text
models/zimage-turbo/       Turbo 完整模型，含 VAE、调度器、分词器、文本编码器和 Transformer
models/zimage/             Base 完整模型，供精细生成和 LoRA 训练使用
models/nitrofusion2/       可选的两步蒸馏权重与匹配适配器
adapters/                  个人训练的 LoRA
runs/                      本地生成记录与评测结果
```

`doctor` 检查依赖、显卡、模型配置、权重分片和启用的可选项。它不会加载大模型或下载文件。检查通过后仍需实际出图确认显存够用。若要使用 [Base](https://huggingface.co/Tongyi-MAI/Z-Image)，执行下面两行，出图时加 `--model zimage --steps 30`。

```bash
hf download Tongyi-MAI/Z-Image --local-dir models/zimage
python -m zimage doctor --model zimage
```

## 3. 直接生成

```bash
python -m zimage generate --model zimage-turbo --precision bf16 \
  --width 1024 --height 1024 --steps 9 --seed 42 \
  --prompt '蓝色水彩封面，雨夜的书店，玻璃上的水珠，招牌写着「山海书局」' \
  --output runs/bookstore.png
```

检查 `runs/bookstore.png` 和 `runs/bookstore.json`。原版 VAE 负责把潜空间结果解码成可见图片。默认启用分块解码，`X-VAE=tiled` 表示该功能已开启。禁用分块后仍使用原版 VAE。与 Z-Image 通道不兼容的旧版 SDXL Tiny VAE 会被拒绝。

输出文件相对于当前工作目录。省略文件名时按模型和种子命名。JSON 含提示词，公开分享前请检查内容。单次命令包含进程启动与模型加载，JSON 中的 `X-Engine-Ms` 只统计进入生成引擎后的耗时。需要持续生图或比较稳态延迟时使用常驻服务。

## 4. 需要 API 时再启动

```bash
python -m pip install -e '.[serve]'
python -m zimage doctor --serve
python -m zimage serve --model zimage-turbo
```

保持这个终端开启。在另一终端依次检查[进程状态](http://127.0.0.1:2028/health)和[就绪状态](http://127.0.0.1:2028/ready)。预热完成后 `/ready` 返回 200，可以从[本机交互文档](http://127.0.0.1:2028/docs)或下方命令请求图片。

```bash
mkdir -p runs
curl --noproxy '*' --fail --show-error --silent http://127.0.0.1:2028/ready
curl --noproxy '*' --fail --show-error --silent \
  -H "X-API-Key: ${ZIMAGE_API_KEY:-}" -H 'Content-Type: application/json' \
  --data '{"prompt":"玻璃窗边的蓝色封面小说，右边一杯咖啡。","seed":42,"steps":9}' \
  -D runs/api.headers -o runs/api.png http://127.0.0.1:2028/generate
```

服务默认仅监听 `127.0.0.1:2028`，按 Ctrl+C 退出。启用鉴权时，向服务和客户端提供相同的 `ZIMAGE_API_KEY`。`curl` 不会自动读取项目的 `.env`。如需外部访问，请先配置访问控制和加密传输。

## 5. 保留常用设置

可复制 [.env.example](../.env.example) 为 `.env`。显式命令选项优先，其次是终端环境变量和本地配置。源码或可编辑安装下，模型与适配器的相对路径以项目根目录为准。普通安装包使用当前工作目录。修改后重启进程。

| 想调整的地方 | 设置 |
| --- | --- |
| 显存压力 | 先减少分辨率，保持 `ZIMAGE_VAE_TILING=1`，再考虑[量化](quantization.md) |
| 加载风格 | `ZIMAGE_LORA_PATH=adapters/style/pytorch_lora_weights.safetensors`，配合训练时所用的模型 |
| 重复请求提速 | 本地生成和 API 默认关闭编译。尝试 `ZIMAGE_TORCH_COMPILE=default` 时，先单独记录首次编译等待。参见[编译模式说明](acceleration.md) |
| 可选解码优化 | 安装兼容的 Torch-TensorRT 后单独尝试 `ZIMAGE_TRT_VAE=1`，需要实测数值和显存 |
| 可选超分 | `ZIMAGE_UPSCALER=1`，另准备 `models/upscaler/RealESRGAN_x2plus.pth`。长边超过 1024 时先缩小再放大，测速时关闭 |
| 端口冲突 | `python -m zimage serve --port 2029`，客户端同步改端口 |

同一块 GPU 做[对照实验](acceleration.md)或[训练](lora.md)前，先退出自己启动的常驻服务，避免显存和耗时相互干扰。
