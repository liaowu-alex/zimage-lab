# 一张卡能否在两秒内返回一张原图？

把耗时拆开看。服务端需要编码提示词、运行去噪网络、解码并压缩 PNG。用户还要等队列和网络。为此，每次请求分别记录排队、模型流水线、整个引擎和 HTTP 往返耗时。最终按客户端的 HTTP 往返判断。

## 第一步 · 先看原版 Turbo 的上限

在空闲的 Linux NVIDIA 主机上按[部署指南](deploy.md)安装环境、下载 Turbo。激活虚拟环境，退出自己启动的 API 服务。实验脚本只会关闭它自己创建的进程。

```bash
python -m pip install -e '.[serve,bench]'
python -m zimage doctor --serve
python -m zimage experiment
python -m zimage experiment --run --out runs/first
```

不加 `--run` 时仅预览。正式实验默认监听 `127.0.0.1:12028`，端口冲突时加 `--port 12029`。每组通过当前 Python 解释器独立启动、预热、采集、退出。启动超时可用 `--ready-timeout` 调整，默认 1800 秒。运行完成后打开 `runs/first/review-compiled/index.html`。遇到失败先查看终端和 `summary.json`，再次运行使用新目录。

编译组默认使用 PyTorch 的 `default` 模式。在 RTX 5090 的一次实测中，`reduce-overhead` 复用了 CUDA Graphs 的输出缓冲区，后续运行覆盖了仍需读取的张量，导致请求失败。若希望单独复测该模式，可以加 `--compile reduce-overhead`，也可选 `--compile max-autotune`。参数只影响表中的四个编译组，baseline 和 nitro 始终关闭编译。

| 组名 | 变化 | 如何理解 |
| --- | --- | --- |
| baseline | 原始 Turbo，BF16，9 步 | [官方示例](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)的步数参数，作为画质参照 |
| compiled | BF16，9 步，编译重复块 | 保留提示词掩码，单独看编译和实数旋转位置编码的影响 |
| fp8 | 动态 FP8，9 步，保留编译 | 与 compiled 组比较量化前后的文字、纹理和耗时 |
| six-bf16 | BF16，6 步，保留编译 | 与 compiled 组比较 BF16 下减少步数的影响 |
| six | 动态 FP8，6 步，保留编译 | 与 six-bf16 组比较同为六步时的精度差异 |
| nitro | 单独选择，BF16，2 步 | 使用另一组蒸馏权重和配套 LoRA，需要额外下载 |

默认只运行 baseline 与 compiled 两组，共 60 张正式样本，每组额外预热两次。确认[动态 FP8](quantization.md)适用后，下面的命令采集五组共 150 张原图。三条 `compare` 命令分别检查九步量化、六步量化和 FP8 减少步数的影响。

```bash
python -m zimage experiment --profiles compiled fp8 six-bf16 six --run --out runs/extended
python -m zimage compare runs/extended/compiled runs/extended/fp8 --out runs/precision-review
python -m zimage compare runs/extended/six-bf16 runs/extended/six --out runs/six-precision-review
python -m zimage compare runs/extended/fp8 runs/extended/six --out runs/steps-review
```

## 第二步 · 单独验证两步蒸馏

如果 Turbo 没同时达到速度和画质目标，可以用 [NitroFusion2](https://github.com/ChenDarYen/NitroFusion2) 做独立实验。它沿用 Turbo 的文本编码器和 VAE，替换图像 Transformer，另加载配套的去蒸馏 LoRA。请保留之前的 `models/zimage-turbo` 目录。

在上面已安装评测组件的环境中执行。下面按默认权重目录下载，使用自定义目录时请相应修改 `--local-dir`。

```bash
python -m pip install -e '.[lora]'
hf download ChenDY/NitroFusion2 \
  --include 'transformer/*' 'nf2-dedistill-lora.safetensors' \
  --local-dir models/nitrofusion2
python -m zimage doctor --model nitrofusion2 --serve
python -m zimage experiment --profiles nitro --run --out runs/two-step
```

此命令会重新测量同机 BF16 基线。按[上游推理配置](https://github.com/ChenDarYen/NitroFusion2/blob/main/inference.py)运行时，两步的调度偏移为 6，噪声序列为 1 和 0.5，第一步的配套 LoRA 强度为 0.5，第二步降到 0。每次请求都会重新设置初始值。实验不额外叠加用户训练的风格 LoRA。直接给原版 Turbo 传 `steps=2` 无法复现此实验。

打开 `runs/two-step/review-nitro/index.html` 检查 30 组原图。重点核对“山海书局”四个字是否完整、竹篮和手指是否融合、远处细线是否丢失。外部的[单卡测试记录](https://inferencekey.com/research/nitrofusion-2-one-step-images)只用于选择实验方向。本仓库没有复用其结果。

## 第三步 · 选择要上线的设置

1. 从 `summary.json` 查各组 P95、最慢一张、两秒内数量、失败率和峰值显存。对照组都使用相同的原生分辨率，不开超分。
2. 在[盲评页](benchmark.md)完成逐张选择并导出 JSON，再结合失败样本判断。任何一个质量明显退步的组合都保留为实验项。
3. 如果快图适合挑构图，细节不够好，只作为可选预览。切换模型后，同一随机种子也不能保证构图完全一致。保留用户选中的原图。
4. 先在单请求条件下做决定。若要评估多人体验，可按[使用文档](../使用文档.md)另测 1、3、5 路并发。

## 引擎改动

- [实数 RoPE 与注意力](../app/accelerate.py)只在启用编译的当前模型实例内替换计算，避免改变其他模型的掩码处理。编译覆盖重复的 Transformer 块。
- [推理循环](../app/inference.py)默认复用显存分配，不逐张强制清缓存。`ZIMAGE_GC_INTERVAL=1` 可用于对照历史行为。
- 运行设备与配置错误会让预热失败。显式要求的 FP8、FlashAttention 或 TensorRT 不可用时，先排查日志，再以单独命名的 BF16 组运行。
