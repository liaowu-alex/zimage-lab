# 验证 1024 × 1024 原生图能否在两秒内返回

先测用户从发送请求到收齐 PNG 的等待时间，再让评审者在隐藏配置和耗时的情况下挑图。测试范围是预热完成、一次只请求一张、没有其他客户排队的情况。可以先用[自动分组实验](acceleration.md)一次跑完。下文逐步拆解每组配置。

## 1. 固定测试环境

按照[部署说明](deploy.md)准备 Python 运行环境和模型权重。在同一台空闲 NVIDIA 主机、同一个虚拟环境运行两组实验，保持显卡、权重、驱动、依赖版本和客户端位置不变。测试结果仅代表本机经 HTTP 调用的等待时间。

进入项目根目录，激活虚拟环境，执行 `python -m pip install -e '.[serve,bench]'` 安装服务与评测依赖。默认权重目录为 `models/`，可通过 `ZIMAGE_MODEL_DIR` 指定绝对路径或相对项目根目录的路径。运行前确认 `zimage-turbo/model_index.json` 存在。若使用多卡机器，可以用 `CUDA_VISIBLE_DEVICES=0` 选择要测试的空闲 GPU。

## 2. 采集 BF16 基线和编译版本

```bash
# 只打印计划
python -m zimage experiment

# 运行基线和编译组
python -m zimage experiment --run --out runs/first
```

也可以直接运行 `python scripts/experiment.py`，参数相同。每组实验使用当前虚拟环境启动一个 Uvicorn 进程，独占本机回环地址 `127.0.0.1:12028`，使用临时随机密钥。端口被占用时请选择空闲的 `--port 12029`。启动超时默认 1800 秒，可以用 `--ready-timeout` 调整。脚本会依次启动各组服务，在结束或中断时回收本次进程。它不会停止已有服务，请先确认显卡有足够空闲显存。

基线关闭适配器、超分、轻量解码与 TensorRT，在原始解码器上启用分块。采样使用 [Z-Image-Turbo 模型卡](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) 的 Diffusers 示例参数 `num_inference_steps=9`。模型卡注明示例实际执行 8 次 DiT 前向计算，下文步数指传给管线的参数。第二组使用相同权重、精度及采样参数，默认启用 `default` 编译。其他模式与 CUDA Graphs 兼容性见[加速说明](acceleration.md)。

每组在服务内部预热后再发 2 次客户端预热请求，然后用 10 条中英文提示词各生成 3 张，种子为 42、43、44。提示词覆盖文字、手指、面部、物件数量、空间关系、插画、建筑线条和远景纹理。[查看提示词](../scripts/benchmark.py)。

## 3. 可选实验

在硬件和环境支持动态 FP8 时，可分别比较九步和六步下的量化效果。每次运行使用新目录。只测 BF16 时，使用 `--profiles compiled six-bf16` 即可，无需 TorchAO。

```bash
python -m zimage experiment --profiles compiled fp8 six-bf16 six --run --out runs/extended
python -m zimage compare runs/extended/compiled runs/extended/fp8 --out runs/precision-review
python -m zimage compare runs/extended/six-bf16 runs/extended/six --out runs/six-precision-review
python -m zimage compare runs/extended/fp8 runs/extended/six --out runs/steps-review
```

若已按[加速说明](acceleration.md)准备好 [NitroFusion2 权重](https://huggingface.co/ChenDY/NitroFusion2) 和配套适配器，可单独测试两步模式。该组更换了模型，应在报告里单列。把原版 Turbo 的步数改为 2 无法复现此实验。

```bash
python -m zimage experiment --profiles nitro --run --out runs/two-step
```

启动或推理失败时，查看终端日志和输出目录的 `summary.json`。核实各组 `report.json` 中的 `actual` 与预期一致。若需评测自己已启动的模型服务，可单独调用 `python -m zimage benchmark --suite --url http://127.0.0.1:2028 --out runs/manual`，按需要传入 `--model`、`--steps` 和 `--timeout`。需要鉴权时通过环境变量 `ZIMAGE_API_KEY` 提供密钥。评估 LoRA 的速度变化时，固定同一个适配器和强度。评估风格学习效果时，改用未参与训练的提示词。

## 4. 离线配对盲评

默认实验完成后，双击 `runs/first/review-compiled/index.html`。其他组对应各自的 `review-组名/index.html`。浏览器无需联网。把整份 `review` 文件夹交给评审者，保留 `pairs/` 子目录。网页按提示词、种子和尺寸配对，随机打乱次序与左右位置。保密范围是看图界面，页面源码含答案。若有多位评审，可分别生成新的目录，避免相互影响。

1. 点击左右图片查看原始 PNG，逐项核对提示词、招牌文字、脸手结构、颜色和细节。不能用“更像基线”代替画质判断。
2. 选出较好的一张，或选择“相当且可用”“均不可用”。全部选完后再揭晓速度和胜负，并导出 JSON。当前选择保存在内存中，请在刷新前完成导出。
3. 针对发现退化的样本，查看对应的种子和提示词。可以用 `--prompt "提示词" --seed 42 --runs 1 --resolutions 1024x1024` 单独复测。保留首轮记录，避免用筛选后的图片替代完整测试。

存在失败请求、配置中途变化、种子和原生尺寸无法确认、超分放大、原图内容改变或两组输入不匹配时，配对工具会停止，先修复原因再重新采集。

## 5. 如实报告结论

每组的 `report.json` 分开保存预热记录、逐张请求与结果、按尺寸汇总的统计值。PNG 原图与报告同目录。速度单位为秒，服务端响应头中的 `Pipeline-Ms`、`Engine-Ms` 单位为毫秒，缺失的值保留为 `null`。

| 指标 | 口径 |
| --- | --- |
| P50 / P95 | 成功请求的中位数 / 排序后第 ⌈0.95 × 成功数⌉ 个值。计时从客户端发起 POST 到收齐响应体，包含排队、生成、编码和网络，不含本地验图和存盘。 |
| 失败率 | 失败数 ÷ 正式请求数。超时、HTTP 错误、返回尺寸不符、PNG 无法读取等单独记录，不自动重试。预热失败也会令命令返回非零。 |
| 两秒达标数 | 成功且耗时 ≤ 2 秒的张数。若 30 张中 29 张达标，应报告 29/30、P95 和最慢值。仅有平均值低于两秒不足以宣称每张达标。 |
| 画质 | 分开报告候选更好、相当且可用、基线更好、均不可用的样本数。记录典型缺陷及原图。 |

建议把“本轮全部样本都在两秒内且盲评未观察到退化”作为严格的试验门槛。需要无失败、所有正式请求耗时 ≤ 2 秒，且没有基线更好或双方均不可用的样本。即使通过，结论也仅限本轮。正式发布前另选真实业务提示词、更换种子、增加独立评审者并重复实验，单独测量冷启动和并发延迟。
