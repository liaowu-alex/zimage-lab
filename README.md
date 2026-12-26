**简体中文** · [English](README.en.md)

# Z-Image Lab

<picture><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python"></picture>
<picture><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></picture>
<picture><img src="https://img.shields.io/badge/RTX_5090-168_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 5090"></picture>
<picture><img src="https://img.shields.io/badge/RTX_4090D-18_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 4090D"></picture>
<picture><img src="https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6" alt="LoRA"></picture>

**Z-Image Lab 是一套在单张 NVIDIA 显卡上部署、加速和评测 [通义 Z-Image](https://github.com/Tongyi-MAI/Z-Image) 的工具。** 创作者可以在本机生成图片，也可以用 [Z-Image Base 训练自己的风格 LoRA](docs/lora.md)。开发者可以通过本地 HTTP 接口把 Z-Image-Turbo 接入产品，用同一批提示词和随机种子测试不同配置，比较等待时间、显存占用和成图细节。

做小说封面时，常常要换十几次构图才能定稿。每次少等一秒很有用，但如果画面里的信纸变成了信封，或者商品上的字标糊了，省下的时间就花在了返工上。我们想知道，**保持原生 1024 × 1024 和九步采样，能不能在两秒内拿到一张可用的图？**

在单张 RTX 5090 上，开启编译和动态 FP8 后，九步生成的中位耗时从 **3.044 秒降到 1.763 秒**。预热后 30 张全部在两秒内返回。在 AI 盲评的 30 对图片中，FP8 版有 2 张胜出，22 张与原版相当且可用。对细节要求高的成品，仍要逐张复核。

另用六种画风对比两张显卡。RTX 4090D 跑 FP8 九步的中位耗时为 **2.753 秒**，六步为 **1.959 秒**。

[怎么提速](#我们做了哪些优化) · [性能对比](#rtx-5090-实测) · [画质对比](#提速后哪些细节会变) · [4090D 与 5090 对比](#rtx-4090d-vs-rtx-5090) · [显卡怎么选](#换一张显卡会怎样) · [部署与调用](#在自己的显卡上运行)

## RTX 5090 自测 · 水彩插画 · 窗边的信 · 种子 43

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

## RTX 4090D vs RTX 5090

**九步能不能在两秒内出图？** 这次实测中，开启编译和动态 FP8 后，5090 的六张图全部达标，4090D 的六张都超过两秒。把 4090D 调到六步，中位耗时降到 **1.959 秒**，六张里有五张达标，最慢一张用了 2.002 秒。

两台机器各用一张卡，分别是 RTX 4090D 24 GB 和 RTX 5090 32 GB。我们让同一只狐狸信使骑车过桥，固定 Z-Image-Turbo、种子 `42` 和原生 1024 × 1024 分辨率。两张卡在每种配置下都跑同一组六条提示词，每条一次。这 36 张单独统计，未计入上面的 150 张或盲评。

| 配置 | 显卡 | 中位耗时 | 最快至最慢 | ≤ 2 秒 | 峰值分配显存 |
|---|---|---:|---:|---:|---:|
| BF16 · 9 步 | RTX 4090D | **5.183 s** | 5.150–5.193 s | 0/6 | 22,017 MiB |
| BF16 · 9 步 | RTX 5090 | **3.075 s** | 3.069–3.086 s | 0/6 | 22,190 MiB |
| FP8 · 9 步 | RTX 4090D | **2.753 s** | 2.656–2.790 s | 0/6 | 16,280 MiB |
| FP8 · 9 步 | RTX 5090 | **1.796 s** | 1.791–1.803 s | 6/6 | 16,387 MiB |
| FP8 · 6 步 | RTX 4090D | **1.959 s** | 1.903–2.002 s | 5/6 | 16,280 MiB |
| FP8 · 6 步 | RTX 5090 | **1.282 s** | 1.274–1.290 s | 6/6 | 16,387 MiB |

BF16 关闭编译，动态 FP8 使用 `torch.compile` 的 `default` 模式。每组预热两次后，从本机发出 HTTP 请求计时到收齐 PNG。4090D 首次跑 FP8 九步时，从模型加载完成到服务预热结束另用了 **210.3 秒**，未计入表中。

[4090D 逐张计时](docs/styles/rtx-4090d/measurements.csv) · [4090D 环境与预热](docs/styles/rtx-4090d/environment.txt) · [5090 逐张计时](docs/styles/measurements.csv) · [5090 环境](docs/styles/environment.txt)

### 黏土定格 · BF16 · 9 步

| RTX 4090D · 5.184 s | RTX 5090 · 3.069 s |
| :---: | :---: |
| <picture><img src="docs/styles/rtx-4090d/02-baseline.png" alt="狐狸信使 · 黏土定格 · BF16 · 9 步 · RTX 4090D" width="420"></picture> | <picture><img src="docs/styles/02-baseline.png" alt="狐狸信使 · 黏土定格 · BF16 · 9 步 · RTX 5090" width="420"></picture> |

两只狐狸都向左骑。左图的蓝色斜挎包在右图变成了双肩包。

### 三维动画 · FP8 · 9 步

| RTX 4090D · 2.748 s | RTX 5090 · 1.795 s |
| :---: | :---: |
| <picture><img src="docs/styles/rtx-4090d/01-fp8.png" alt="狐狸信使 · 三维动画 · FP8 · 9 步 · RTX 4090D" width="420"></picture> | <picture><img src="docs/styles/01-fp8.png" alt="狐狸信使 · 三维动画 · FP8 · 9 步 · RTX 5090" width="420"></picture> |

两张图的灯塔都在左边。4090D 生成的狐狸朝左，5090 生成的狐狸朝右，前轮上方还能看到落日。

### 水墨动画 · FP8 · 6 步

| RTX 4090D · 1.922 s | RTX 5090 · 1.287 s |
| :---: | :---: |
| <picture><img src="docs/styles/rtx-4090d/04-six.png" alt="狐狸信使 · 水墨动画 · FP8 · 6 步 · RTX 4090D" width="420"></picture> | <picture><img src="docs/styles/04-six.png" alt="狐狸信使 · 水墨动画 · FP8 · 6 步 · RTX 5090" width="420"></picture> |

狐狸的骑行方向和灯塔的位置都换了。做连续镜头时，即使固定种子，换机器后也要重新检查构图。

**[查看六种画风的全部 36 张原图、提示词和耗时 →](docs/styles/)**　另有赛璐璐、剪纸和像素画。

## 换一张显卡会怎样

**选卡建议**　如果要保留九步且希望预热后两秒内出图，优先考虑 5090。用 4090D 快速预览时可以试试六步，但要检查画面细节。两台机器的驱动和显存设置有差异，六张样图只能反映这轮测试。

**项目历史记录**　[旧版 v1.2.0](docs/verification.md#其他显卡的记录) 在 RTX 4090 上使用 FP8，生成一张 1024 × 1024 图片的耗时从八步约 5.8 秒降至六步约 4.7 秒。旧版记录未附逐张计时和原图，本版尚未完成标准 RTX 4090 的复测，表中的 RTX 4090D 单独统计。

### 公开测评 · Z-Image-Turbo

想看同样的画面在不同显卡上差多少，先看 Comfy Workflow 的[同提示词、同种子出图](https://www.youtube.com/watch?v=ALEDES9IkOs&t=182s)和[三卡计时表](https://www.youtube.com/watch?v=ALEDES9IkOs&t=194s)。这组 1024 × 1024、八步测试中，作者报告 3060、4090、5090 预热后每张约需 21、3.8、2.9 秒。

下表来自其他作者。除 4060 外均为 1024 × 1024。各家使用的精度、显存调度和计时范围不同，建议只在同一测评内比较。

| 显卡 | 测试设置 | 单张耗时 | 来源 |
| --- | --- | --- | --- |
| RTX 4090 · 24 GB | BF16，9 步，从文本编码到 VAE 解码完成，不含 PNG 编码 | **4.50 秒**，每轮计时 10 张，取 3 轮中位数 | [ModelsThatRun · 14 组样图](https://modelsthatrun.dev/models/z-image/) |
| RTX 3090 · 24 GB | ComfyUI，BF16，8 步，复用提示词编码 | **7.2 秒**，预热后 3 次中位数 | [InsiderLLM](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/) |
| RTX 3060 · 12 GB | 同上，部分权重从系统内存调入 | **19.4 秒**，预热后 3 次中位数 | [InsiderLLM](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/) |
| RTX 3060 · 12 GB | INT8 ConvRot，9 步，CFG 1，种子 42 | 平均 **21.6 秒** | [MediaPixel · 人像、街景与商品](https://games.mediapixel.kr/blog/qwen-image-2-1-vs-image-models-rtx-3060-12gb) |
| RTX 4060 · 8 GB | **784 × 1296**，9 步，CFG 2.5，两种 FP8 各 5 张 | E4M3FN 平均 **43.3 秒**，fast 平均 **30.8 秒** | [rehiro · 竖图对照](https://note.com/re_76enree4/n/ndc309cc95038) |
| RTX 2060 · 6 GB | ComfyUI，系统内存 32 GB，分别加载两种权重 | BF16 权重约 **48.7–50.4 秒**，Q4_K_M 约 **36.4–38.1 秒** | [Low VRAM Lab · 两种权重的样图](https://note.com/lowvramlab/n/n2564b6aa5b8f) |
| RTX 5080 · 16 GB | ComfyUI，8 步，预热后各跑 2 次 | BF16 为 8.72 / 5.93 秒，INT8 配混合 FP8 文本编码器为 3.03 / 3.05 秒 | [spareilleux · 同种子量化对照](https://spareilleux.github.io/learn/comfyui/08-recent-models-quantization/) |

在 [4090 的 14 组样图](https://modelsthatrun.dev/models/z-image/)里，水彩灯塔能看出纸张纹理，但要求无品牌的表盘多出了一行虚构字标。做商品图时，除了看速度，也要逐字核对。

### 公开测评样图 · 3060 和 3090 上的渔夫

对比两张图表的 **A7** 格。渔夫低头补网，左边停着蓝色小船。两张缩略图的构图很接近。图表展示各配置首次正式计时的结果，表中耗时取三次中位数。

| [RTX 3060](https://github.com/msb-msb/insiderllm-bench-results/tree/bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/rushuna-2026-12-01) · 第 4 行第 1 格 | [RTX 3090](https://github.com/msb-msb/insiderllm-bench-results/tree/bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/tamanna-2026-11-30) · 第 4 行第 4 格 |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/msb-msb/insiderllm-bench-results@bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/rushuna-2026-12-01/contact-sheet-scored0.png" alt="InsiderLLM 的 3060 测试图表，A7 为 Z-Image-Turbo" width="440"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/msb-msb/insiderllm-bench-results@bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/tamanna-2026-11-30/contact-sheet-scored0.png" alt="InsiderLLM 的 3090 测试图表，A7 为 Z-Image-Turbo" width="440"></picture> |

<sub>图表来自 <a href="https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/">InsiderLLM</a> · <a href="https://github.com/msb-msb/insiderllm-bench-results/tree/bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11">原始测试记录</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>，原图未修改。</sub>

### 社区样图 · 三种风格

这三张图来自独立的 Z-Image-Turbo 作品集。它们展示不同的画风，不参与上表测速或本项目的盲评。

| [蒸汽朋克 · 机械鱼](https://github.com/camenduru/awesome-z-image-turbo#cases-64) | [创意广告 · 咖啡豆星球](https://github.com/camenduru/awesome-z-image-turbo#cases-100) | [胶片风景 · 浮空岛](https://github.com/camenduru/awesome-z-image-turbo#cases-30) |
| :---: | :---: | :---: |
| <picture><img src="https://github.com/user-attachments/assets/bdda207a-9751-428c-a2ed-fd214efec8fd" alt="蒸汽朋克机械鱼，观察黄铜和齿轮细节" width="300"></picture> | <picture><img src="https://github.com/user-attachments/assets/a2ccbace-ecc2-48a0-9453-d437953079e4" alt="咖啡豆星球创意广告，观察实物与手绘线条" width="300"></picture> | <picture><img src="https://github.com/user-attachments/assets/bc214ea5-f6bf-4a48-83be-1f051139919a" alt="胶片风浮空岛，观察云层和建筑轮廓" width="300"></picture> |
| 看齿轮与黄铜纹理 | 看实物与手绘线条的衔接 | 看远处建筑与云层的层次 |

<sub>图片 © 2025 <a href="https://github.com/camenduru">@camenduru</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>，原图未修改。提示词从左到右由 <a href="https://github.com/f-is-h">@f-is-h</a>、<a href="https://x.com/azed_ai">@azed_ai</a>、<a href="https://x.com/dotey">@dotey</a> 提供。</sub>

### 我的显卡能直接运行吗？

- **RTX 4090 / 3090**　主引擎要求原生 BF16，动态 FP8 还要求[计算能力](https://developer.nvidia.com/cuda/gpus)至少为 8.9。4090 可以先试九步动态 FP8，3090 先试 BF16。先跑单图，确认显存够用再启动服务。
- **16 GB 或更低**　本轮动态 FP8 请求的峰值为 16,387 MiB，已略高于 16 GiB，还没算驱动开销。3060 和 4060 的公开结果依赖各自的工作流。在支持原生 BF16 的卡上可先试下文的 768 单图命令或单独评估 [GGUF](docs/quantization.md#gguf)。若权重加载时就显存不足，减少步数无济于事。
- **RTX 2060**　公开测评里的 BF16 指权重格式。2060 不支持原生 BF16，无法通过本项目的[主引擎检查](app/inference.py)。想在 6 GB 上尝试，可参考上表的 ComfyUI 方案。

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
<summary>复测五组配置或生成六种画风</summary>

确认单卡能运行九步 BF16 基线，已安装 TorchAO，并已停止常驻服务。实验会自动加入基线，依次启动和关闭各组服务。

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage experiment --profiles compiled fp8 six six-bf16 \
  --compile default --run --out runs/full
```

查看 `runs/full/summary.json` 和 `runs/full/review-fp8/index.html`。只跑 BF16 时，将 `--profiles` 后的四项改为 `compiled six-bf16`，无需 TorchAO。去掉 `--run` 只预览计划。若只有 FP8 能装下，使用上一步的 `benchmark`，完整实验会在 BF16 基线失败时停止。

另有一组[画风提示词](scripts/style_prompts.json)，保持狐狸骑车过桥的场景和种子 42，切换赛璐璐、三维动画、黏土定格、剪纸、水墨和像素画，另附四条人像与场景测试。以下命令默认跑 10 条提示词，[本次画风对比](docs/styles/)只使用前 6 条。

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

上面的克隆命令跳过了两组原图。需要本地原图时，在项目根目录运行 `git sparse-checkout add docs/rtx5090 docs/styles`。模型权重需另行下载。Base LoRA 微调和 NitroFusion2 两步蒸馏均未计入这次 Turbo 实测。

[版本记录](CHANGELOG.md) · [通义 Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [第三方说明](THIRD_PARTY_NOTICES.md)
