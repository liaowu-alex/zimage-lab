# 验证记录

## CPU 功能验证

首轮功能验证运行在 Apple Silicon Mac 的 CPU 上。使用 Python 3.13、PyTorch 2.11.0、Diffusers 0.38.0、Transformers 4.57.6 和 PEFT 0.18.1。加入图集校验后，在包含全部原图的工作区使用摘要匹配的上游训练脚本离线复跑，96 项测试全部通过。

| 已执行 | 观察结果 | 能说明什么 |
| --- | --- | --- |
| `generate` 与原生 VAE | 单次调用生成一张 64 × 64 PNG 和同名 JSON，重名时在加载前退出 | 只在测试中把设备切换为 CPU，常规生成使用 CUDA |
| 基础安装隔离检查 | 去掉 Web 服务、PEFT、TorchVision 与 TorchAO 后，用微型模型分别走通 Turbo 和 Base 路径 | 单图生成无需服务或训练组件 |
| 微型 Qwen3、Z-Image Transformer、VAE 经 FastAPI 生成 PNG | 同种子的两次 64 × 64 请求字节相同，换种子得到不同结果 | 可复现请求与图片返回路径 |
| 随机微型模型，单张纯色图，一次优化步 | 权重成对且非零，加载强度 0.8 后预测变化，数值有限 | Base LoRA 的训练、保存、回读和推理接入 |
| 带掩码的注意力、实数旋转位置编码、CPU Dynamo eager 后端 | 与参考实现逐元素比较，在测试容差内一致 | 小模型数值检查。未覆盖 NVIDIA 编译内核 |
| 两步调度逻辑，微型模型与测试适配器 | 连续两次请求均按 0.5、0.0 切换，固定种子输出一致 | 调度和每次请求重置。未用真实 NitroFusion2 权重 |
| FP8 文件与量化层筛选 | 通过小型浮点文件加载、异常缩放值拒绝、敏感层排除测试 | 不包含 GPU 量化乘法验证 |
| 服务状态、队列、错误、鉴权 | 预热失败可见，满队列拒绝，任务异常后仍可接收请求 | 服务行为和单线程约束 |
| 评测工具与盲评 | 校验提示词、种子、尺寸、文件摘要、异常样本、候选配置、临时服务进程回收 | 用合成数据验证流程，正式速度与画质另测 |

### 复跑 CPU 测试

在独立环境中安装[训练与测试依赖](../pyproject.toml)，保存固定版本的[官方训练脚本](lora.md)。测试会校验脚本摘要，使用随机初始化的微型模型离线训练。省略 `ZIMAGE_TEST_TRAINER` 会跳过上游脚本集成测试。按首页命令克隆时会跳过原图校验，运行 `git sparse-checkout add docs/rtx5090` 可补齐图集后复测。

```bash
python3 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install -e '.[test,train]'
curl -fL -o "$VIRTUAL_ENV/train_dreambooth_lora_z_image.py" \
  https://raw.githubusercontent.com/huggingface/diffusers/v0.38.0/examples/dreambooth/train_dreambooth_lora_z_image.py
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 ZIMAGE_TEST_TRAINER="$VIRTUAL_ENV/train_dreambooth_lora_z_image.py" \
  python -m pytest -q tests
```

## RTX 5090 单卡实测

本轮使用 Z-Image-Turbo 完整权重。每组单独启动服务，服务预热后再发两次预热请求。正式采集覆盖 10 条中英文提示词和种子 42、43、44，共 30 张原生 1024 × 1024 PNG。每次只生成一张，沿用原生 VAE 分块解码，关闭超分、LoRA 和 TensorRT。步数为传给管线的参数。

计时从同机客户端发起 HTTP 请求到收齐 PNG，包含生成与编码，排除模型加载、首次编译、预热、客户端验图和存盘。P50 为中位数，P95 取排序后第 29 张。显存为 PyTorch 分配峰值。数字仅适用于本轮单请求测试，不能推算公网、多用户或冷启动延迟。

### 逐张核对

打开[场景文件夹](rtx5090/)，选一个种子。每张图下方给出本机请求耗时。用文件名中的样本编号和配置名匹配[逐张记录](rtx5090/measurements.csv)的 `sample_index` 与 `mode`。例如，`watercolor/16-fp8.png` 对应种子 43、样本 16、九步动态 FP8。可用 `png_sha256` 核对原始文件。

### 怎么复算每项优化的收益

同一个样本编号对应相同的提示词、种子和原生尺寸。固定步数比较 `compiled` 和 `fp8`，可以看九步时量化的影响。固定精度比较 `fp8` 和 `six`，可以看动态 FP8 下减少步数的影响。基线与 `compiled` 之间同时启用了实数旋转位置编码和重复块编译，只能报告整套编译路径的收益。

中位耗时降幅 = (1 − 调整后 P50 ÷ 调整前 P50) × 100%。每组都从未舍入的秒数计算。各行基准不同，百分比不能直接相加。在包含图集的仓库根目录执行以下命令，只需要 Python 标准库。

```bash
python - <<'PY'
import csv
from collections import defaultdict
from statistics import median

runs = defaultdict(dict)
with open("docs/rtx5090/measurements.csv", encoding="utf-8-sig", newline="") as f:
    for row in csv.DictReader(f):
        key = (row["sample_index"], row["prompt"], row["seed"])
        run = runs[row["mode"]]
        assert key not in run
        run[key] = float(row["http_seconds"])

for a, b in [("baseline", "compiled"), ("compiled", "fp8"),
             ("six-bf16", "six"), ("compiled", "six-bf16"), ("fp8", "six")]:
    assert runs[a].keys() == runs[b].keys() and len(runs[a]) == 30
    before, after = median(runs[a].values()), median(runs[b].values())
    print(f"{a} -> {b}   {before:.3f}s -> {after:.3f}s   {1-after/before:.1%}")
PY
```

本轮九步动态 FP8 服务在权重加载后，先用默认六步生成一张 1024 × 1024 图片，记录的引擎耗时为 65.463 秒。服务就绪后，客户端才按九步发送两次预热请求和 30 次计时请求。该数值只描述这次启动过程中的一次预热，不能用作完整冷启动时间或九步的单张延迟。

### 首轮与复测

首轮使用驱动 580.76.05。BF16 九步基线的 P50 为 3.100 秒、P95 为 3.130 秒，0/30 张在两秒内返回。三个 `reduce-overhead` 组均在预热时触发 CUDA Graphs 输出张量被后续运行覆盖的错误，未产生有效加速样本。复测把编译模式改为 `default`，同时增加六步 BF16 对照。由于换过主机和驱动，复测重新采集基线，分开报告两轮数据。

### 同机复测结果

复测环境为单张 NVIDIA GeForce RTX 5090（32607 MiB），驱动 595.71.05，Python 3.12，PyTorch 2.11.0+cu128，TorchAO 0.17.0+cu128，Triton 3.6.0，Diffusers 0.38.0，Transformers 4.57.6。两组动态 FP8 都记录到 TorchAO 处理 238 个参数张量。

| 组别 | P50 秒 | P95 秒 | 最慢 秒 | ≤ 2 秒 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 九步原版 | 3.044 | 3.062 | 3.070 | 0/30 | 22189 |
| BF16 九步编译 | 2.608 | 2.622 | 2.624 | 0/30 | 22189 |
| 动态 FP8 九步编译 | 1.763 | 1.778 | 1.779 | 30/30 | 16387 |
| 动态 FP8 六步编译 | 1.262 | 1.273 | 1.274 | 30/30 | 16387 |
| BF16 六步编译 | 1.821 | 1.830 | 1.831 | 30/30 | 22189 |

五组共 150 次正式请求，失败 0 次。逐张复算了耗时、SHA-256、文件尺寸和提示词与种子的配对，未发现空白或组内重复图。相对同机原版，九步动态 FP8 的中位耗时缩短 42.1%，六步动态 FP8 缩短 58.5%。如需保留九步采样，可从[九步 FP8 服务配置](../使用文档.md#试用-rtx-5090-上的九步-fp8-配置)开始。确认素材细节后再考虑减步。

### 两秒内的图能不能用？

对三个速度达标的组各取全部 30 张，与同机 BF16 九步原版随机换边。每组由一个 AI 评阅，只提供两张原图和提示词，记录选择后再揭晓配置。每对只有一票。这里记录原始判断，供筛查缺陷，尚未经过人工验收。

| 候选组 | 候选更好 | 相当且可用 | 原版更好 | 两张均不可用 |
| --- | ---: | ---: | ---: | ---: |
| 动态 FP8 九步 | 2 | 22 | 3 | 3 |
| 动态 FP8 六步 | 2 | 19 | 4 | 5 |
| BF16 六步 | 0 | 23 | 2 | 5 |

九步 FP8 在书店招牌场景（种子 42）保留了「山海书局」四个字。机械表特写（种子 43）中，原版表盘主字标的笔画更清楚，FP8 版出现了粘连。红壶场景（种子 43）要求两颗柠檬，原版和三组候选都画出了三颗。两张均不可用，可能源于模型本身对数量、空间关系等提示的理解偏差。

各组对直栏杆等细节的要求松紧不同，票数不宜用来做跨组排名。没有一组满足[严格验收条件](benchmark.md#5-如实报告结论)。优先考虑九步 FP8 是因为保持步数时已能满足两秒目标。六步 FP8 可用于快速挑图，对字标、产品轮廓和手部动作有要求时仍需逐张检查。

### 复跑单卡实验

按[部署指南](deploy.md)准备权重和 PyTorch。使用与 PyTorch 匹配的 CUDA 版 TorchAO，再在空闲的 Linux 单卡机器执行下列命令。指定一个尚未使用的输出目录。

```bash
python -m pip install -e '.[serve,bench,fp8]'
python -m zimage doctor --serve
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage experiment --profiles compiled fp8 six six-bf16 \
  --compile default --run --ready-timeout 950 --out runs/5090
```

核对 `runs/5090/summary.json` 和各组 `report.json`，再打开 `runs/5090/review-组名/index.html` 查看随机换边的对照图。[评测指南](benchmark.md)说明了如何按文字、手脸、纹理和提示词要求逐对评判。文件完整性与耗时达标不代表画质达标。

本次没有取得完整的 NitroFusion2 权重，未测两步蒸馏。真实素材的 LoRA 训练、GGUF、FlashAttention、TensorRT 和多用户并发也不在本轮单卡测试范围内。

## 其他显卡的记录

**历史记录**　2026 年 5 月 26 日的旧版 v1.2.0 发布说明记录了 RTX 4090 上 Turbo FP8 的步数调整。1024 × 1024 从八步约 5.8 秒降到六步约 4.7 秒，1728 × 1152 从约 10 秒降到约 8 秒。这里只能对照同一份记录中的前后变化。旧版没有随附这批请求的原图、逐张计时、预热条件或盲评。没有用它推算本版在标准 24 GB 4090 上的 P50，也未将历史样本并入 5090 的统计。

**公开对照**　[InsiderLLM 的 3090 与 3060 测试](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/)使用 ComfyUI 0.46.0、固定摄影提示词、BF16 和八步采样。它在预热并复用提示词编码后取三次中位数，3060 上会从系统内存调入权重。[5080 上的精度对照](https://spareilleux.github.io/learn/comfyui/08-recent-models-quantization/)使用 ComfyUI 0.36.0，先跑种子 42，再记录 43、44 的服务端执行时间。该例同时调整了去噪网络与文本编码器的精度，不能单独归因于某一层的量化。

**在本项目上补测**　先确认显卡与精度兼容，记录驱动、依赖版本、模型和可用显存。能装下 BF16 时使用[五组实验](#复跑单卡实验)，不支持动态 FP8 时只测 `compiled six-bf16` 加默认基线。若只能启动一种精度的服务，按[首页](../README.md#在自己的显卡上运行)的两组 `benchmark` 命令对照步数。保留失败记录。改变分辨率、量化方案或权重后应另外报告。
