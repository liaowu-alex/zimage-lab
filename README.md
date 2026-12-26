**简体中文** · [English](README.en.md)

# Z-Image Lab

<picture><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python"></picture>
<picture><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></picture>
<picture><img src="https://img.shields.io/badge/RTX_5090-150_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 5090"></picture>
<picture><img src="https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6" alt="LoRA"></picture>

在本地运行 Z-Image、训练风格 LoRA，用相同的提示词和种子对比不同配置的速度与画质。

**单张 RTX 5090，原生 1024 × 1024。** Z-Image-Turbo 保留 9 步，启用编译与动态 FP8 后，预热后的中位耗时从 **3.044 秒降到 1.763 秒**。减到 6 步后是 **1.262 秒**。两组 FP8 各 30 张全部在两秒内返回。

[生成第一张图](#生成第一张图) · [性能数据](#rtx-5090-实测) · [配对盲评](#配对盲评)

## 提速后，哪些细节会变？

每组使用同一条提示词、同一个种子。图下是单次请求的实测耗时。对比中间和右边两张 FP8 图，可以单独看减少采样步数的影响。

### 水彩插画 · 窗边的信 · 种子 43

> 蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。

| BF16 · 9 步原版 | 动态 FP8 · 9 步编译 | 动态 FP8 · 6 步编译 |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-baseline.png" alt="窗边的信 · 43 · BF16 · 9 步原版" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-fp8.png" alt="窗边的信 · 43 · 动态 FP8 · 9 步编译" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-six.png" alt="窗边的信 · 43 · 动态 FP8 · 6 步编译" width="320"></picture> |
| 3.052 s | 1.778 s | 1.262 s |

两张 FP8 图都保留了右上角的留白。九步时少年手里是一张信纸，六步时变成了带黄色封口的信封。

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

[150 条逐张数据](docs/rtx5090/measurements.csv) · [90 条 AI 盲评](docs/rtx5090/review.csv)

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
git clone --filter=blob:none --sparse https://github.com/liaowu-alex/zimage-lab.git
cd zimage-lab
git sparse-checkout set app scripts tests zimage docs/licenses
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

### 用同一场景比较六种画风

这组提示词供本地复跑，未计入上面的 150 张实测图。固定种子 `42`，让穿黄雨衣的狐狸骑车过桥。前六条[提示词](scripts/style_prompts.json)只换画风，依次测试赛璐璐、三维动画、黏土定格、剪纸、水墨和像素画。后四条测试陶艺师、列车乘客、峡谷和温室阅览室。

```bash
python -m zimage experiment --styles --run --out runs/styles
```

默认比较九步 BF16、九步动态 FP8 和六步动态 FP8。每组预热 2 次，生成 10 张 1024 × 1024 的图，单独记录耗时。打开 `runs/styles/review-fp8/index.html` 或 `runs/styles/review-six/index.html` 与原版并排看图。去掉 `--run` 只预览计划。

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

上面的克隆命令跳过了约 202 MiB 的图集。需要本地原图时，在项目根目录运行 `git sparse-checkout add docs/rtx5090`。模型权重需另行下载。Base LoRA 微调和 NitroFusion2 两步蒸馏均未计入这次 Turbo 实测。

[版本记录](CHANGELOG.md) · [通义 Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [第三方说明](THIRD_PARTY_NOTICES.md)
