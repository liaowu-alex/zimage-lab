**简体中文** · [English](README.en.md)

# Z-Image Lab

<picture><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python"></picture>
<picture><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></picture>
<picture><img src="https://img.shields.io/badge/RTX_5090-150_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 5090"></picture>
<picture><img src="https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6" alt="LoRA"></picture>

**Z-Image Lab 是一套在单张 NVIDIA 显卡上部署、加速和评测 [通义 Z-Image](https://github.com/Tongyi-MAI/Z-Image) 的工具。** 创作者可以在本机生成图片，也可以用 [Z-Image Base 训练自己的风格 LoRA](docs/lora.md)。开发者可以通过本地 HTTP 接口把 Z-Image-Turbo 接入产品，用同一批提示词和随机种子测试不同配置，比较等待时间、显存占用和成图细节。

做小说封面时，常常要换十几次构图才能定稿。每次少等一秒很有用，但如果画面里的信纸变成了信封，或者商品上的字标糊了，省下的时间就花在了返工上。我们想知道，**保持原生 1024 × 1024 和九步采样，能不能在两秒内拿到一张可用的图？**

在单张 RTX 5090 上，开启编译和动态 FP8 后，九步生成的中位耗时从 **3.044 秒降到 1.763 秒**。预热后 30 张全部在两秒内返回。在 AI 盲评的 30 对图片中，FP8 版有 2 张胜出，22 张与原版相当且可用。对细节要求高的成品，仍要逐张复核。

[怎么提速](#我们做了哪些优化) · [性能对比](#rtx-5090-实测) · [画质对比](#提速后哪些细节会变) · [显卡怎么选](#换一张显卡会怎样) · [部署与调用](#在自己的显卡上运行)

## 水彩插画 · 窗边的信 · 种子 43

> 蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-baseline.png" alt="窗边的信 · 43 · BF16 · 9 步原版" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-fp8.png" alt="窗边的信 · 43 · 动态 FP8 · 9 步编译" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-six.png" alt="窗边的信 · 43 · 动态 FP8 · 6 步编译" width="320"></picture> |
| 3.052 s | 1.778 s | 1.262 s |

两张 FP8 图都保留了右上角的留白。九步时少年手里是一张信纸，六步时变成了带黄色封口的信封。

## 我们做了哪些优化

BF16 是这里用来对照的 16 位计算精度。动态 FP8 让模型的部分运算改用 8 位精度。步数控制模型反复去噪的次数。两者可以分开调，所以我们先保留九步看量化的影响，再试减少步数。

| 遇到的问题 | 做法 | 取舍 |
| --- | --- | --- |
| 反复启动进程，每次都要加载权重 | 让模型留在[本地服务](使用文档.md)里，预热完成再接收请求 | 连续出图能复用已加载的模型，空闲时也会占显存 |
| 每一步都要重复运行相同的网络模块 | 用实数运算实现旋转位置编码，保留注意力掩码，编译 [Transformer 重复块](app/inference.py) | 首次编译耗时，固定尺寸反复生成更合适 |
| 大量矩阵运算占用显存 | 用 TorchAO 对[注意力和前馈网络中符合条件的线性层](app/accelerate.py)做动态 FP8 量化，保留文本编码器和原生 VAE 的精度 | 需要硬件和算子支持，细字及纹理可能变化 |
| 挑构图时还想再快一点 | 在同一精度下把采样步数从 9 降到 6 | 减少去噪计算，可能改变物件形状。本轮显存峰值没有随步数下降 |

五组都使用同一套 Turbo 权重、原生 VAE 分块解码和 SDPA，关闭超分、LoRA 和 TensorRT。初次测试时，`reduce-overhead` 模式复用的输出缓冲区被后续计算覆盖，复测改用 `default`。[实现细节与复测记录](docs/verification.md#rtx-5090-单卡实测)

## RTX 5090 实测

**测试环境**　单张 RTX 5090 32 GB，驱动 595.71.05，Python 3.12，PyTorch 2.11.0+cu128，TorchAO 0.17.0+cu128，Diffusers 0.38.0。每组在服务就绪后再预热 2 次，依次跑 10 条中英文提示词 × 3 个种子。150 次正式请求全部成功。

| 配置 | P50 秒 | P95 秒 | 最慢 秒 | ≤ 2 秒 | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 · 9 步原版 | 3.044 | 3.062 | 3.070 | 0/30 | 22,189 |
| BF16 · 9 步编译 | 2.608 | 2.622 | 2.624 | 0/30 | 22,189 |
| 动态 FP8 · 9 步编译 | 1.763 | 1.778 | 1.779 | 30/30 | 16,387 |
| BF16 · 6 步编译 | 1.821 | 1.830 | 1.831 | 30/30 | 22,189 |
| 动态 FP8 · 6 步编译 | 1.262 | 1.273 | 1.274 | 30/30 | 16,387 |

**每个改动分别省了多少时间？** 下表比较同一批 30 个样本的 P50，每行都以箭头左侧为基准。各行降幅不能相加。[用原始数据复算，无需 GPU](docs/verification.md#怎么复算每项优化的收益)

| 保持不变 | 调整项 | P50 前 → 后 | 耗时减少 |
| --- | --- | ---: | ---: |
| BF16，9 步 | 关闭 → 开启编译路径 | 3.044 → 2.608 秒 | 14.3% |
| 已编译，9 步 | BF16 → 动态 FP8 | 2.608 → 1.763 秒 | 32.4% |
| 已编译，6 步 | BF16 → 动态 FP8 | 1.821 → 1.262 秒 | 30.7% |
| 已编译，BF16 | 9 步 → 6 步 | 2.608 → 1.821 秒 | 30.2% |
| 已编译，动态 FP8 | 9 步 → 6 步 | 1.763 → 1.262 秒 | 28.4% |

**怎么选**　优先试 **九步动态 FP8**，保留步数就能把中位耗时缩短 42.1%，峰值显存减少 5,802 MiB。反复挑构图可以试 **六步动态 FP8**，同样 30 张的请求耗时合计从九步 FP8 的 52.88 秒降到 37.81 秒。没有 FP8 支持但显存充足，可试 **六步编译 BF16**。文字和精细产品图保留 **九步 BF16 原版** 作参照。

**两秒从何时算起？** 从同机发出 HTTP 请求到收齐 PNG，包含推理、VAE 解码、PNG 编码和传输。P50 是中位数，P95 是从快到慢第 29 张。显存取单次请求期间 PyTorch 已分配内存的峰值。模型加载、首次编译、预热、验图和存盘另计。例如九步 FP8 组启动时，服务内部的一次六步预热就用了约 65 秒。首次启动和多人排队都要另测。

这里的步数是传给管线的参数。[官方 Diffusers 示例](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)传入 9，实际执行 8 次去噪网络前向计算。[逐张数据](docs/rtx5090/measurements.csv) · [计时方法](docs/benchmark.md)

## 提速后，哪些细节会变？

每组使用同一条提示词、同一个种子。图下是单次请求的实测耗时。对比中间和右边两张 FP8 图，可以单独看减少采样步数的影响。

### 人像摄影 · 小提琴手 · 种子 42

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/violinist/03-baseline.png" alt="小提琴手 · 42 · BF16 · 9 步原版" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/violinist/03-fp8.png" alt="小提琴手 · 42 · 动态 FP8 · 9 步编译" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/violinist/03-six.png" alt="小提琴手 · 42 · 动态 FP8 · 6 步编译" width="320"></picture> |
| 3.029 s | 1.751 s | 1.257 s |

三张图都能看清卷发和脸颊上的雀斑。再看握弓的手，手指的轮廓也都在。

### 街头夜景 · 雨后夜市 · 种子 42

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/night-market/08-baseline.png" alt="雨后夜市 · 42 · BF16 · 9 步原版" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/night-market/08-fp8.png" alt="雨后夜市 · 42 · 动态 FP8 · 9 步编译" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/night-market/08-six.png" alt="雨后夜市 · 42 · 动态 FP8 · 6 步编译" width="320"></picture> |
| 3.043 s | 1.762 s | 1.264 s |

三张图都保留了伞下两人的对视和笑容。背景里还能看清自行车和湿路上的灯光倒影。

### 自然风光 · 雪山日出 · 种子 42

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/mountains/07-baseline.png" alt="雪山日出 · 42 · BF16 · 9 步原版" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/mountains/07-fp8.png" alt="雪山日出 · 42 · 动态 FP8 · 9 步编译" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/mountains/07-six.png" alt="雪山日出 · 42 · 动态 FP8 · 6 步编译" width="320"></picture> |
| 3.046 s | 1.764 s | 1.263 s |

九步 BF16 的山顶晨光更明显。看前景的松枝，六步 FP8 的松针分叉少了一些细节。

### 产品特写 · 机械表 · 种子 43

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watch/15-baseline.png" alt="机械表 · 43 · BF16 · 9 步原版" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watch/15-fp8.png" alt="机械表 · 43 · 动态 FP8 · 9 步编译" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watch/15-six.png" alt="机械表 · 43 · 动态 FP8 · 6 步编译" width="320"></picture> |
| 3.039 s | 1.761 s | 1.255 s |

两张 FP8 图的表盘字母都有笔画粘连。做产品图时，可以放大检查字标和分刻线。

**[查看更多对比 →](docs/rtx5090/)**　10 个场景 × 3 个种子 × 5 种配置，共 150 张原图。打开场景文件夹，还能对比书店招牌上的汉字、编竹篮的手指和弧形楼梯的线条。

### 配对盲评

三组速度达标的候选分别与未编译的九步 BF16 比较。每对使用相同的提示词和种子，随机交换左右位置。AI 只看提示词和原图，每对投一票。

| 对照九步 BF16 原版 | 候选更好 | 相当且可用 | 原版更好 | 两张均不可用 |
| --- | ---: | ---: | ---: | ---: |
| FP8 · 9 步 | 2 | 22 | 3 | 3 |
| BF16 · 6 步 | 0 | 23 | 2 | 5 |
| FP8 · 6 步 | 2 | 19 | 4 | 5 |

小提琴手和雨后夜市各有 9 对，全部获评相当且可用。机械表种子 43 的三组对比都由原版胜出。红壶种子 43 要求两颗柠檬，原版和三个候选却都画了三颗。**速度达标，画质仍需验收。** 这 90 票只用来筛查问题，没有直接盲评六步与九步 FP8，也没有一组通过[严格画质门槛](docs/benchmark.md#5-如实报告结论)。[查看盲评记录](docs/rtx5090/review.csv)

## 换一张显卡会怎样

本版完成整套五组测试的显卡只有 RTX 5090。下面是同一模型在其他环境的 **历史记录和外部参考**，分辨率均为 1024 × 1024。只在同一套测试内比较速度。

| 显卡 | 数据来源和配置 | 记录的单张耗时 |
| --- | --- | --- |
| RTX 4090 | [旧版 v1.2.0 记录](docs/verification.md#其他显卡的记录)，Turbo FP8 | 8 步约 5.8 秒，6 步约 4.7 秒 |
| RTX 3090 24 GiB | [InsiderLLM](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/)，ComfyUI，BF16，8 步 | 预热后 3 次的中位数 7.2 秒 |
| RTX 3060 12 GiB | [同一组测试](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/)，BF16，8 步，部分权重从系统内存调入 | 预热后 3 次的中位数 19.4 秒 |
| RTX 5080 16 GB | [ComfyUI 量化实测与同种子样张](https://spareilleux.github.io/learn/comfyui/08-recent-models-quantization/)，8 步 | BF16 两次为 8.72 / 5.93 秒，INT8 网络搭配混合 FP8 文本编码器为 3.03 / 3.05 秒 |

3090 和 3060 的测试已缓存提示词编码。5080 的样张里，同一个节拍器在 BF16 和 INT8 下外观接近，换到 NVFP4 后大小和背景物件有变化。不同框架的显存调度和计时范围不同，无法据此推算本项目在这些卡上的速度或画质。

- **24 GiB 左右**　先看[显卡计算能力](https://developer.nvidia.com/cuda/gpus)。本项目的动态 FP8 至少需要 8.9，4090 可以先试九步 FP8，3090 走 BF16。先跑单图，确认能装下再启动服务。显卡算得慢，首先影响的是等待时间。为适应显存而换精度、缩尺寸或减少步数时，还要重新检查画面。
- **16 GiB 或更低**　本轮 FP8 请求峰值 16,387 MiB，已经略高于 16 GiB 的 16,384 MiB，还没算驱动和其他进程。先用下文的 768 单图命令试显存。加载时就失败，降低步数无济于事，可单独评估 [GGUF](docs/quantization.md#gguf) 或改用更大显存的显卡。

## 在自己的显卡上运行

### 1. 安装并下载模型

以下命令适用于 Linux、Python 3.11 或 3.12、原生支持 BF16 的 NVIDIA 显卡和兼容 CUDA 12.8 的驱动。使用全新环境，无需 Docker。已有 [Turbo 权重](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) 时，按[本地路径说明](docs/deploy.md)配置后跳过最后一行。

```bash
git clone --filter=blob:none --sparse https://github.com/liaowu-alex/zimage-lab.git
cd zimage-lab
git sparse-checkout set app scripts tests zimage docs/licenses
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[serve,bench]'
hf download Tongyi-MAI/Z-Image-Turbo --local-dir models/zimage-turbo
```

### 2. 选择精度并检查环境

**动态 FP8** 适用于计算能力 ≥ 8.9 且显存充足的显卡，直接加载刚才的 Turbo 权重。

```bash
python -m pip install 'torchao==0.17.0+cu128' --index-url https://download.pytorch.org/whl/cu128
export ZIMAGE_PRECISION=fp8-dynamic
```

**只用 BF16** 时，跳过上面两行，改为运行 `export ZIMAGE_PRECISION=bf16`。选好之后，在同一个终端执行检查。

```bash
export ZIMAGE_MODE=single ZIMAGE_ATTENTION=sdpa ZIMAGE_VAE_TILING=1
python -m zimage doctor --model zimage-turbo --serve
```

`doctor` 检查依赖、显卡和模型文件，不会加载权重。检查通过再继续。

<details>
<summary>显存紧张或只想出一张图？先试 768 × 768</summary>

```bash
python -m zimage generate --model zimage-turbo --precision "$ZIMAGE_PRECISION" \
  --compile off --width 768 --height 768 --steps 9 --seed 43 \
  --prompt '蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。' \
  --output runs/probe-768.png
```

打开 `runs/probe-768.png` 看图，同名 JSON 记录参数。单图模式完成后自动退出。通过后可以把宽高都改成 `1024`，换一个输出文件名再试。降分辨率可以减少生成时的显存占用，无法缩小权重。常驻服务启动时会先预热 1024 × 1024，768 成功不代表服务能启动。

</details>

### 3. 启动常驻服务

在终端 A 运行，保持窗口开启。需要九步 BF16 原版作对照时，设置 `ZIMAGE_PRECISION=bf16` 并把 `--compile default` 改为 `--compile off`。

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage serve --model zimage-turbo --precision "$ZIMAGE_PRECISION" \
  --compile default --host 127.0.0.1 --port 2028
```

在终端 B 进入同一个 `zimage-lab` 目录，检查服务是否就绪。

```bash
source .venv/bin/activate
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
curl --noproxy '*' -fsS http://127.0.0.1:2028/ready
```

看到 `"ready":true` 后继续。若返回 503，查看 [本机状态](http://127.0.0.1:2028/health)。预热期间等它完成，状态为 `failed` 时检查终端 A 的日志。若设置了鉴权，两个终端都要导出相同的 `ZIMAGE_API_KEY`。

### 4. 生成第一组对比图

在终端 B 运行。两次请求复用同一个服务，提示词和种子与上面的水彩封面一致。**Turbo 默认六步，九步要写在每次请求的 `steps` 里。**

```bash
python - <<'PY'
import os
from pathlib import Path
from time import perf_counter
import requests

out = Path("runs")
out.mkdir(exist_ok=True)
params = {
    "prompt": "蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。",
    "width": 1024, "height": 1024, "seed": 43,
}
with requests.Session() as client:
    client.trust_env = False
    client.headers["X-API-Key"] = os.getenv("ZIMAGE_API_KEY", "")
    for steps in (9, 6):
        start = perf_counter()
        r = client.post("http://127.0.0.1:2028/generate",
                        json={**params, "steps": steps}, timeout=300)
        r.raise_for_status()
        elapsed = perf_counter() - start
        file = out / f"cover-{steps}.png"
        file.write_bytes(r.content)
        print(file, f"{elapsed:.3f}s", r.headers["X-Precision"],
              r.headers["X-Compile"], r.headers["X-Steps"], r.headers["X-Native-Size"])
PY
```

打开 `runs/cover-9.png` 和 `runs/cover-6.png` 并排看。使用推荐配置时，第一行应显示 `fp8-dynamic default 9 1024x1024`。再次执行会覆盖这两张示例图，换提示词前请先保存喜欢的版本。把相同的 `POST /generate` 接入产品时，每次返回一张 PNG。[接口参数和错误处理](使用文档.md#调用-api)

### 5. 验证你的机器是否达标

单张图只能用来检查流程。在终端 B 运行下面三条命令，分别对九步和六步预热 2 次、各生成 30 张，再把相同提示词和种子的图片随机换边。

```bash
python -m zimage benchmark --url http://127.0.0.1:2028 \
  --suite --steps 9 --out runs/nine
python -m zimage benchmark --url http://127.0.0.1:2028 \
  --suite --steps 6 --out runs/six
python -m zimage compare runs/nine runs/six --out runs/steps-review
```

先打开 `runs/steps-review/index.html` 挑图，再打开 `runs/nine/report.json` 和 `runs/six/report.json`。在 `summary["1024x1024"]` 下比较 `p50` 和 `p95`。要达到首页的速度目标，需要 `within_2s` 为 30、`failed` 为 0，且预热没有报错。

如果六步图的招牌文字、手指或商品细节退化，就保留九步或回到 BF16 核对。完成后在终端 A 按 **Ctrl+C** 释放显存。再次测量请换新的输出目录。

<details>
<summary>复测首页全部五组或补测六种画风</summary>

确认单卡能运行九步 BF16 基线，已安装 TorchAO，并已停止常驻服务。实验会自动加入基线，依次启动和关闭各组服务。

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage experiment --profiles compiled fp8 six six-bf16 \
  --compile default --run --out runs/full
```

查看 `runs/full/summary.json` 和 `runs/full/review-fp8/index.html`。只跑 BF16 时，将 `--profiles` 后的四项改为 `compiled six-bf16`，无需 TorchAO。去掉 `--run` 只预览计划。若只有 FP8 能装下，使用上一步的 `benchmark`，完整实验会在 BF16 基线失败时停止。

另有一组[画风提示词](scripts/style_prompts.json)，保持狐狸骑车过桥的场景和种子 42，切换赛璐璐、三维动画、黏土定格、剪纸、水墨和像素画，另附四条人像与场景测试。此实验独立于上面的 150 张实测图。

```bash
python -m zimage experiment --styles --run --out runs/styles
```

</details>

## 项目指南

| 任务 | 从这里开始 |
| --- | --- |
| 模型部署 | [下载权重与单图生成](docs/deploy.md) · [本地 HTTP 服务](使用文档.md) |
| 模型量化 | [选择 BF16、动态 FP8、预量化 FP8 或 GGUF](docs/quantization.md) |
| 模型微调 | [用自己的插画训练 Z-Image Base 风格 LoRA](docs/lora.md) |
| 推理加速 | [拆开测试编译、量化、减步和两步蒸馏](docs/acceleration.md) |
| 性能评测 | [生成配对盲评页、检查耗时与失败率](docs/benchmark.md) |

上面的克隆命令跳过了约 202 MiB 的图集。需要本地原图时，在项目根目录运行 `git sparse-checkout add docs/rtx5090`。模型权重需另行下载。Base LoRA 微调和 NitroFusion2 两步蒸馏均未计入这次 Turbo 实测。

[版本记录](CHANGELOG.md) · [通义 Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [第三方说明](THIRD_PARTY_NOTICES.md)
