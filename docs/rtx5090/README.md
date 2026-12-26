[简体中文](../../README.md) · [English](../../README.en.md)

# RTX 5090 · 原图对照 / Sample gallery

四个场景，每个场景固定提示词与种子。下方直接展示 1024 × 1024 的原始 PNG。图下为单次请求耗时。每组完整的 30 次请求见[逐张数据](measurements.csv)，[AI 盲评](review.csv)只覆盖达到两秒目标的三组候选。

Each scene uses one prompt and seed across five configurations. The images below are native 1024 × 1024 PNGs. Times are individual local HTTP requests. The [measurements](measurements.csv) include all 150 requests. The [AI review](review.csv) covers the three candidates that met the two-second target.

| CSV `mode` | Precision | Steps | torch.compile |
| --- | --- | ---: | --- |
| `baseline` | BF16 | 9 | Off |
| `compiled` | BF16 | 9 | default |
| `fp8` | Dynamic FP8 | 9 | default |
| `six-bf16` | BF16 | 6 | default |
| `six` | Dynamic FP8 | 6 | default |

对照各场景标题中的样本编号和表头中的配置名，在逐张数据中按 `sample_index` 和 `mode` 查找用时与文件校验值。

Match the sample number in each heading and the configuration above each image to `sample_index` and `mode` in the CSV for timings and SHA-256.

## 窗边的信 / A letter by the window · Seed 43

Sample `16`

> 蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。

Blue watercolor novel cover. A white-haired boy writes a letter by the window. Leave the top right clear. No text.

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-baseline.png" alt="A letter by the window · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-compiled.png" alt="A letter by the window · BF16 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-fp8.png" alt="A letter by the window · FP8 · 9 steps · compiled" width="320"></picture> |
| 3.052 s | 2.613 s | 1.778 s |

| `six-bf16` | `six` |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-six-bf16.png" alt="A letter by the window · BF16 · 6 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-six.png" alt="A letter by the window · FP8 · 6 steps · compiled" width="480"></picture> |
| 1.824 s | 1.262 s |

## 书店招牌 / Bookstore sign · Seed 42

Sample `0`

> 早晨的小书店，木门上只有一块写着「山海书局」的蓝色招牌，正面摄影。

A small bookstore in the morning, photographed head-on. A single blue sign on the wooden door reads 山海书局.

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-baseline.png" alt="Bookstore sign · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-compiled.png" alt="Bookstore sign · BF16 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-fp8.png" alt="Bookstore sign · FP8 · 9 steps · compiled" width="320"></picture> |
| 3.030 s | 2.596 s | 1.747 s |

| `six-bf16` | `six` |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-six-bf16.png" alt="Bookstore sign · BF16 · 6 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-six.png" alt="Bookstore sign · FP8 · 6 steps · compiled" width="480"></picture> |
| 1.813 s | 1.253 s |

## 机械表 / Mechanical watch · Seed 43

Sample `15`

> Macro product photo of a mechanical watch, polished steel, thin engraved lines, black velvet.

机械表微距产品照，抛光钢材，精细刻线，黑色天鹅绒。

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-baseline.png" alt="Mechanical watch · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-compiled.png" alt="Mechanical watch · BF16 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-fp8.png" alt="Mechanical watch · FP8 · 9 steps · compiled" width="320"></picture> |
| 3.039 s | 2.604 s | 1.761 s |

| `six-bf16` | `six` |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-six-bf16.png" alt="Mechanical watch · BF16 · 6 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-six.png" alt="Mechanical watch · FP8 · 6 steps · compiled" width="480"></picture> |
| 1.816 s | 1.255 s |

## 红壶与柠檬 / Teapot and lemons · Seed 43

Sample `14`

> 一只红色陶壶，左边两颗柠檬，右边一个透明水杯，俯拍白桌面。

Overhead view of a red ceramic teapot on a white table, two lemons to its left and a clear drinking glass to its right.

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-baseline.png" alt="Teapot and lemons · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-compiled.png" alt="Teapot and lemons · BF16 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-fp8.png" alt="Teapot and lemons · FP8 · 9 steps · compiled" width="320"></picture> |
| 3.039 s | 2.608 s | 1.762 s |

| `six-bf16` | `six` |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-six-bf16.png" alt="Teapot and lemons · BF16 · 6 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-six.png" alt="Teapot and lemons · FP8 · 6 steps · compiled" width="480"></picture> |
| 1.818 s | 1.256 s |

提示词要求壶左侧有两颗柠檬。数一数画面中的柠檬，再检查它们相对壶的位置。

The prompt asks for two lemons to the left of the pot. Check the count and the placement separately.
