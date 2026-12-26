# 用一组插画训练 Z-Image Base 风格 LoRA

假设要给新故事画一张封面，沿用系列插画的纸张纹理和冷暖配色。下面用一个共享触发词做 DreamBooth 微调，冻结原模型，只训练 Transformer 注意力层的 LoRA。训练完成后，可在本机直接生成两张图，检查新风格对构图和细节的影响。

这里使用 [Z-Image Base](https://huggingface.co/Tongyi-MAI/Z-Image) 和 [Diffusers 官方训练示例](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/README_z_image.md)。训练和推理请使用同一份 Base 权重。Turbo 的少步特性来自蒸馏，直接套用普通训练流程可能丢掉这种能力，详见 [Turbo 微调策略](https://huggingface.co/blog/kelseye/training-strategies-of-z-image-turbo)。如果只想验证两秒出图，可以直接看[加速与评测](benchmark.md)。

## 1. 创建 Python 环境，检查图片

从项目根目录执行。以下命令适用于 Python 3.11 或 3.12。使用支持 BF16 的 Linux NVIDIA 主机训练时，先按 [PyTorch 安装指引](https://pytorch.org/get-started/previous-versions/)选择与驱动匹配的版本。下面以 CUDA 12.8 为例。在 Mac 上只做数据检查或微型测试时，跳过带 `cu128` 的安装命令。

```bash
python3 -m venv .venv-lora
source .venv-lora/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[train]'
python -m pip check
mkdir -p datasets/style runs
```

在 `datasets/style` 放入自己有权用于训练的图片。可以先选 12 张画风相近、内容不同的插画，另外留几张参考图放在训练目录外，供后续评审。目录中只放独立的 JPG、PNG 或 WebP 静态图片，避免子目录、隐藏文件和逐图说明文件。这个流程共用一个触发词。训练会裁成正方形，尽量让主体靠近中心。

```bash
python -m zimage train --prompt 'alexink illustration'
```

未加 `--run` 时只解码检查图片并打印训练计划。留意短边低于目标尺寸的图片数量。检查不需要 GPU、模型权重或上游训练脚本，也不会写入权重。

## 2. 准备官方脚本和 Base 模型

在开始训练的机器上激活上一步的虚拟环境。下载固定版本的[官方训练脚本](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/train_dreambooth_lora_z_image.py)，保存在 `.venv-lora/train_dreambooth_lora_z_image.py`。如果已经有该脚本，可在训练命令中用 `--trainer` 指定本地路径。

```bash
python - <<'PY'
from pathlib import Path
from urllib.request import urlretrieve

name = "train_dreambooth_lora_z_image.py"
url = "https://raw.githubusercontent.com/huggingface/diffusers/v0.38.0/examples/dreambooth/"
urlretrieve(url + name, Path(".venv-lora") / name)
PY
```

以下命令下载完整的 Base 模型。已有本地权重或只做文末的 CPU 验证时可以跳过。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("Tongyi-MAI/Z-Image", local_dir="models/zimage")
PY
```

[训练入口](../scripts/train_lora.py) 会检查脚本的 SHA-256、模型目录与调度器设置。官方 [Base 调度器](https://huggingface.co/Tongyi-MAI/Z-Image/blob/main/scheduler/scheduler_config.json) 使用 shift 6，[Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/main/scheduler/scheduler_config.json) 使用 shift 3。

默认模型路径为 `models/zimage`。如果模型位于 `/data/models/zimage`，可以设置 `export ZIMAGE_MODEL_DIR=/data/models`，`python -m zimage train` 也会自动使用该目录下的 `zimage`。如需单独指定训练路径，可加 `--model /data/models/zimage`。训练命令接收具体目录，生成命令用 `--model zimage` 选择模型。

## 3. 先验证一步，再正式训练

确认同一张显卡上没有其他占用大量显存的进程。在训练主机执行以下命令。

```bash
python -m zimage train --prompt 'alexink illustration' \
  --steps 1 --resolution 512 --output adapters/smoke --run
```

出现 `Verified` 表示导出文件包含成对的 LoRA 参数，数值有限且 B 矩阵产生了更新。一步只能验证训练流程。确认显存有余量后，换一个新的输出目录跑完整实验。

```bash
python -m zimage train --prompt 'alexink illustration' \
  --rank 8 --lr 0.0001 --steps 300 --resolution 768 --seed 42 \
  --output adapters/style --run
```

这组参数是起点。每批一张，梯度累积 4 次，使用梯度检查点、潜空间缓存和 CPU 卸载。显存不足时可先尝试 512 分辨率。训练时 Hugging Face 处于离线模式，无需上传数据。请保留 TensorBoard 日志、参数与权重，重复实验使用新的输出目录。

完成后检查本地文件 `adapters/style/pytorch_lora_weights.safetensors`。

## 4. 直接在本机对照两张图

用同一个触发词、提示词、种子和步数。第一张使用原模型，第二张加载刚才的适配器，强度设为 0.8。两条命令可独立运行。

```bash
python -m zimage generate --model zimage \
  --prompt 'alexink illustration, 雨夜的书店，窗边一盏暖灯，透明雨伞靠在门口' \
  --seed 42 --steps 30 --output runs/base.png

python -m zimage generate --model zimage \
  --prompt 'alexink illustration, 雨夜的书店，窗边一盏暖灯，透明雨伞靠在门口' \
  --seed 42 --steps 30 --output runs/style.png \
  --lora adapters/style/pytorch_lora_weights.safetensors --scale 0.8
```

打开 `runs/base.png` 和 `runs/style.png`。对照预留插画的纸张纹理和配色，再看雨伞和灯是否画对。若开始重复训练图的构图，可调低 `--scale`，同时换一个输出文件名保留前一版。回到原模型时，省略 `--lora` 和 `--scale`，同时确保 `.env` 和终端中的 `ZIMAGE_LORA_PATH` 为空。

## 5. 可选的配对盲评

要检查效果能否跨种子保持稳定，可以在同一台机器开两个终端，各自在项目根目录激活 `.venv-lora`。先安装附加依赖。

```bash
python -m pip install -e '.[train,serve,bench]'
```

在终端 A 启动本地 Base 推理，保持前台运行。

```bash
python -m zimage serve --model zimage
```

在终端 B 收集原模型的三张图。若开启了鉴权，请先在该终端设置与推理端一致的 `ZIMAGE_API_KEY`。

```bash
python -m zimage benchmark --model zimage --steps 30 --seed 42 --runs 3 \
  --resolutions 1024x1024 --out runs/base-set \
  --prompt 'alexink illustration, 雨夜的书店，窗边一盏暖灯，透明雨伞靠在门口'
```

采集结束后，在终端 A 按 Ctrl+C，等待进程结束，再使用同一模型加载适配器。

```bash
python -m zimage serve --model zimage \
  --lora adapters/style/pytorch_lora_weights.safetensors --scale 0.8
```

回到终端 B，保持输入不变，采集新风格并生成离线盲评页。

```bash
python -m zimage benchmark --model zimage --steps 30 --seed 42 --runs 3 \
  --resolutions 1024x1024 --out runs/style-set \
  --prompt 'alexink illustration, 雨夜的书店，窗边一盏暖灯，透明雨伞靠在门口'

python -m zimage compare runs/base-set runs/style-set --out runs/style-review
```

打开 `runs/style-review/index.html`。先选图，再看生成设置。继续换几组训练集中没出现过的场景，每次使用全新的输出目录。保留所有结果，避免只挑一张。结束后可在终端 A 按 Ctrl+C 释放显存。

## 可选的离线 CPU 验证

完成第 1 步的环境准备并保存第 2 步的官方脚本后，可以跳过真实模型下载，在 CPU 上运行集成测试。它用随机初始化的微型 Z-Image、Qwen3、VAE 和一张纯色图，训练一个优化步，回读适配器，再检查同一种子的预测是否变化。这个测试只验证代码和组件兼容性，无法预测完整模型的画质、显存或延迟。

```bash
python -m pip install -e '.[train,test]'
ZIMAGE_TEST_TRAINER=.venv-lora/train_dreambooth_lora_z_image.py \
  python -m pytest -q tests/test_lora_training.py
```
