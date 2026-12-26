# 选择生图精度

先固定模型、步数、提示词和随机种子，确认原始精度出图正常。用 `X-Precision` 查看实际执行路径，检查调试日志中 TorchAO 替换的参数数量，在同样的原生尺寸下记录速度和峰值显存。

| 服务参数 | 权重来源 | 适用场景 |
| --- | --- | --- |
| `ZIMAGE_PRECISION=bf16` | 原始本地权重 | 质量参照、风格 LoRA、两步蒸馏 |
| `ZIMAGE_PRECISION=fp8-dynamic` | 加载时量化原始 Transformer 的部分线性层 | 先试这个 FP8 方案，无需另一份权重 |
| `ZIMAGE_PRECISION=fp8` | 预转换、无额外缩放因子的 Turbo FP8 单文件 | 复用已知转换方式的权重 |
| `ZIMAGE_MODEL=zimage-turbo-gguf` | 本地兼容的 GGUF Transformer | 独立评估低比特权重的显存与解码开销 |

## 从原始权重测 FP8

部署环境使用 [TorchAO](https://github.com/pytorch/ao/blob/v0.17.0/torchao/quantization/quant_api.py) 的动态激活和权重量化。服务仅选择满足形状要求的注意力和前馈线性层。时间步、文本投影、调制、最终输出、VAE 与文本编码器不主动做 FP8 量化。低精度可能改变小字和微小纹理。用[同一步数对照](acceleration.md)决定是否保留。

在[基础安装](deploy.md)的环境中执行。下例针对 CUDA 12.8 的 PyTorch 2.11，显卡计算能力需达到 8.9 或以上。先用同一段文字和种子做单图检查。

```bash
python -m pip install 'torchao==0.17.0+cu128' --index-url https://download.pytorch.org/whl/cu128
ZIMAGE_PRECISION=fp8-dynamic python -m zimage doctor
python -m zimage generate --precision bf16 --steps 9 --seed 42 --prompt '旧书店的招牌「山海书局」' --output runs/bf16.png
python -m zimage generate --precision fp8-dynamic --steps 9 --seed 42 --prompt '旧书店的招牌「山海书局」' --output runs/fp8.png
```

对照两个 JSON 的 `metrics` 中的 `X-Precision`、`X-Peak-VRAM-MiB` 和 `X-Engine-Ms`。单图生成需要重新加载模型。稳态耗时请按[评测指南](benchmark.md)另外测量。

若显卡或运行库不支持，改成 `ZIMAGE_PRECISION=bf16`。量化流程在加载时运行，峰值显存可能高于稳定推理阶段。单看权重文件大小不能判断整套服务能否装进显存。

## 已有 FP8 文件

通过 `ZIMAGE_FP8_MODEL=models/zimage-fp8/z-image-turbo-fp8.safetensors` 指定实际文件，并传入 `--precision fp8`。支持完整且无附加缩放因子的 Transformer。服务先核对参数名和尺寸，再把权重读入高精度参数，交给 TorchAO 重新计算运行时缩放。此路径会发生重新量化，无法还原首次转换损失的细节。

带独立 scale、权重缺失、形状不符或不含 Float8 张量的检查点会被拒绝。不要删掉文件中的缩放数据来绕过检查。回到原始权重，使用动态量化即可。`auto` 只在单模型 Turbo、未加载 LoRA 且存在匹配路径时选择 FP8 文件。正式对照请显式设置精度。

## GGUF

准备与 Z-Image Turbo 匹配的单文件，并保留 Turbo 的调度器、配置、文本编码器和 VAE。将文件放入 `models/gguf`。按实际文件名改下面的示例。

```bash
python -m pip install -e '.[gguf]'
export ZIMAGE_GGUF_MODEL=models/gguf/turbo.gguf
python -m zimage doctor --model zimage-turbo-gguf
python -m zimage generate --model zimage-turbo-gguf --precision bf16 --compile off --steps 9 --seed 42 \
  --prompt '旧书店的招牌「山海书局」' --output runs/gguf.png
```

这里用 [Diffusers GGUF 加载器](https://huggingface.co/docs/diffusers/v0.38.0/en/quantization/gguf)，权重保持量化存储，计算时按需转为 BF16。`/generate-gguf` 是另一套可选 C++ 引擎。`scripts/benchmark.py` 对照的是主接口 `/generate`。不要把不同引擎的成绩合并。

## 如何算单张成本

对每次完整批次，记录从分配机器到释放机器实际计费的总秒数、每小时单价和固定费用。以最终被采纳的图片为分母，包含预热、失败和重试所花的时间。

```text
批次费用 = 计费秒数 ÷ 3600 × 每小时单价 + 本批次其他费用
每张成功图成本 = 批次费用 ÷ 成功出图数
每张采用图成本 = 批次费用 ÷ 最终采用数
```

分母为零时标记“没有可用样本”。盲评显示哪种配置更好，实际采用数应由业务单独记录。
