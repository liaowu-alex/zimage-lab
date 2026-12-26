**简体中文** · [English](README.en.md)

# Z-Image Lab

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](docs/deploy.md)
[![RTX 5090](https://img.shields.io/badge/RTX_5090-150_PNGs-527A14?logo=nvidia&logoColor=white)](docs/rtx5090/measurements.csv)
[![LoRA](https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6)](docs/lora.md)

在本地运行 Z-Image，训练风格 LoRA，用同一组提示词和种子比较量化、编译和采样步数对出图速度与画质的影响。

**单张 RTX 5090，原生 1024 × 1024。** Z-Image-Turbo 保留 9 步，启用编译与动态 FP8 后，预热后的中位耗时从 **3.044 秒降到 1.763 秒**。减到 6 步后是 **1.262 秒**。两组 FP8 各 30 张全部在两秒内返回。

### 同一封信，三种画法

> 蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| [![窗边的信 · baseline · 43](docs/rtx5090/16-baseline.png)](docs/rtx5090/16-baseline.png) | [![窗边的信 · fp8 · 43](docs/rtx5090/16-fp8.png)](docs/rtx5090/16-fp8.png) | [![窗边的信 · six · 43](docs/rtx5090/16-six.png)](docs/rtx5090/16-six.png) |
| 3.052 s | 1.778 s | 1.262 s |

种子 `43`。三张都留出了放书名的位置。看左手握住的信纸、笔杆和窗扣，六步版里，纸张的折角和窗框的结构都变了。图下标的是**这一张的实际用时**。点击图片可看原始 PNG。

[五种配置的 20 张原图](docs/rtx5090/README.md) · [150 条逐张数据](docs/rtx5090/measurements.csv) · [90 条 AI 盲评](docs/rtx5090/review.csv) · [生成第一张图](#生成第一张图)

## RTX 5090 实测

每组使用相同的 10 条中英文提示词和 3 个种子（42、43、44）。服务就绪后先发 2 次预热请求，再逐张生成 30 张图。五组共 150 次正式请求，失败 0 次。

| 配置 | P50 秒 | P95 秒 | 最慢 秒 | ≤ 2 秒 | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 · 9 步原版 | 3.044 | 3.062 | 3.070 | 0/30 | 22,189 |
| BF16 · 9 步编译 | 2.608 | 2.622 | 2.624 | 0/30 | 22,189 |
| 动态 FP8 · 9 步编译 | 1.763 | 1.778 | 1.779 | 30/30 | 16,387 |
| BF16 · 6 步编译 | 1.821 | 1.830 | 1.831 | 30/30 | 22,189 |
| 动态 FP8 · 6 步编译 | 1.262 | 1.273 | 1.274 | 30/30 | 16,387 |

**怎么选**　想保留九步，先试动态 FP8，耗时中位数缩短了 42.1%。只想快速选构图，可以试六步 FP8，缩短了 58.5%。想沿用 BF16，六步编译版也有 30/30 张在两秒内返回。

**计时范围**　从本机发出 HTTP 请求到收齐 PNG，含推理、原生 VAE 分块解码、编码和本机传输。模型加载、首次编译、预热及客户端验图和存盘另计。P50 是中位数，P95 是从快到慢第 29 张。显存取 PyTorch 分配峰值。首张图和多用户并发的耗时会不同。

**环境**　RTX 5090（32 GB），驱动 595.71.05，Python 3.12，PyTorch 2.11.0+cu128，TorchAO 0.17.0+cu128，Diffusers 0.38.0。编译使用 `default`。本轮未启用超分、LoRA 或 TensorRT。[完整验证记录与首轮编译失败原因](docs/verification.md#rtx-5090-单卡实测)

## 提速后，哪些细节会变？

### 书店招牌 · 种子 42

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| [![书店招牌 · baseline · 42](docs/rtx5090/00-baseline.png)](docs/rtx5090/00-baseline.png) | [![书店招牌 · fp8 · 42](docs/rtx5090/00-fp8.png)](docs/rtx5090/00-fp8.png) | [![书店招牌 · six · 42](docs/rtx5090/00-six.png)](docs/rtx5090/00-six.png) |
| 3.030 s | 1.747 s | 1.253 s |

三张都写对了「山海书局」。放大看招牌边缘，六步版少了一圈细白边。

### 机械表 · 种子 43

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| [![机械表 · baseline · 43](docs/rtx5090/15-baseline.png)](docs/rtx5090/15-baseline.png) | [![机械表 · fp8 · 43](docs/rtx5090/15-fp8.png)](docs/rtx5090/15-fp8.png) | [![机械表 · six · 43](docs/rtx5090/15-six.png)](docs/rtx5090/15-six.png) |
| 3.039 s | 1.761 s | 1.255 s |

看表盘中间的字标。原版的字母更容易分辨，两个 FP8 版本都出现了笔画粘连。要做产品图，建议保留九步 BF16 作对照，再检查小字和刻度。

[红壶与柠檬的对照](docs/rtx5090/README.md#红壶与柠檬--teapot-and-lemons--seed-43)还显示了另一类问题。提示词要求壶左侧有两颗柠檬，原版和三组达标候选都画出了三颗。遇到数量错误，只切换精度未必能解决。

### 配对盲评

把三组达到两秒目标的候选分别与九步 BF16 原版随机换边。每对只给 AI 看提示词和两张原图，投一票后再揭晓配置。

| 对照九步 BF16 原版 | 候选更好 | 相当且可用 | 原版更好 | 两张均不可用 |
| --- | ---: | ---: | ---: | ---: |
| FP8 · 9 步 | 2 | 22 | 3 | 3 |
| BF16 · 6 步 | 0 | 23 | 2 | 5 |
| FP8 · 6 步 | 2 | 19 | 4 | 5 |

这是 **AI 初筛**，尚未经过人工验收。各组评阅尺度可能不同，不能根据票数给配置排名。本轮没有一组通过[严格画质验收](docs/benchmark.md#5-如实报告结论)。

## 生成第一张图

在支持原生 BF16 的 NVIDIA 显卡上使用 Linux 与 Python 3.11 或 3.12。下面用 CUDA 12.8 版 PyTorch 和首页水彩封面的原始提示词。如果已有 [Turbo 权重](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)，可按[本地路径设置](docs/deploy.md)跳过下载。

```bash
git clone https://github.com/liaowu-alex/zimage-lab.git
cd zimage-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
hf download Tongyi-MAI/Z-Image-Turbo --local-dir models/zimage-turbo
python -m zimage doctor
python -m zimage generate --width 1024 --height 1024 --steps 9 --seed 43 \
  --output runs/cover.png \
  --prompt '蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。'
```

打开 `runs/cover.png` 看图，打开 `runs/cover.json` 查参数。命令保存后退出，重跑请换输出文件名。单次运行会加载模型，测稳态速度请用下面的实验命令。

## 复跑五组实验

在同一虚拟环境、空闲的单卡 Linux 主机上执行。实验自动加入九步 BF16 原版，并为每组单独启停本地服务。去掉 `--run` 可先预览计划。

```bash
python -m pip install 'torchao==0.17.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[serve,bench,fp8]'
python -m zimage doctor --serve
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage experiment --profiles compiled fp8 six six-bf16 \
  --compile default --run --ready-timeout 950 --out runs/5090
```

查看 `runs/5090/summary.json` 中的耗时。用浏览器打开 `runs/5090/review-fp8/index.html`，先选图，再看哪一侧是 FP8。再次测试时请换一个空的输出目录。首轮 `reduce-overhead` 触发了 CUDA Graphs 输出覆盖错误，表中五组均来自改用 `default` 后的同机复测。

### 单独使用九步 FP8

安装上面的依赖后，等实验结束再启动服务。向本机 `/generate` 发送请求时显式传入 `"steps": 9`。[查看请求示例](使用文档.md#调用-api)

```bash
ZIMAGE_ATTENTION=sdpa ZIMAGE_VAE_TILING=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 \
  python -m zimage serve --model zimage-turbo --precision fp8-dynamic --compile default
```

## 项目指南

| 任务 | 从这里开始 |
| --- | --- |
| 模型部署 | [下载权重与单图生成](docs/deploy.md) · [本地 HTTP 服务](使用文档.md) |
| 模型量化 | [选择 BF16、动态 FP8、预量化 FP8 或 GGUF](docs/quantization.md) |
| 模型微调 | [用自己的插画训练 Z-Image Base 风格 LoRA](docs/lora.md) |
| 推理加速 | [拆开测试编译、量化、减步和两步蒸馏](docs/acceleration.md) |
| 性能评测 | [生成配对盲评页、检查耗时与失败率](docs/benchmark.md) |

仓库包含评测提示词和精选原图。模型权重需另行下载。Base LoRA 微调和 NitroFusion2 两步蒸馏均未计入这次 Turbo 实测。

[版本记录](CHANGELOG.md) · [通义 Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [第三方说明](THIRD_PARTY_NOTICES.md)
