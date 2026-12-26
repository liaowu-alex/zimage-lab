[简体中文](../../README.md) · [English](../../README.en.md)

# RTX 5090 · 原图对照 / Sample gallery

四个场景，每个场景固定提示词与种子。点击图片查看未经缩放处理的原始 PNG。图下为单次请求耗时。每组完整的 30 次请求见[逐张数据](measurements.csv)，[AI 盲评](review.csv)只覆盖达到两秒目标的三组候选。

Each scene uses one prompt and seed across five configurations. Click any image for the native 1024 × 1024 PNG. Times are individual local HTTP requests. The [measurements](measurements.csv) include all 150 requests. The [AI review](review.csv) covers the three candidates that met the two-second target.

| CSV `mode` | Precision | Steps | torch.compile |
| --- | --- | ---: | --- |
| `baseline` | BF16 | 9 | Off |
| `compiled` | BF16 | 9 | default |
| `fp8` | Dynamic FP8 | 9 | default |
| `six-bf16` | BF16 | 6 | default |
| `six` | Dynamic FP8 | 6 | default |

文件名以样本序号开头。用 `sample_index` 和 `mode` 在表格中查找用时与文件校验值。

Match the numeric filename prefix and the rest of the stem to `sample_index` and `mode` in the CSV to check timing and SHA-256.

## 窗边的信 / A letter by the window · Seed 43

> 蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。

Blue watercolor novel cover. A white-haired boy writes a letter by the window. Leave the top right clear. No text.

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| [![A letter by the window · baseline · 43](16-baseline.png)](16-baseline.png) | [![A letter by the window · compiled · 43](16-compiled.png)](16-compiled.png) | [![A letter by the window · fp8 · 43](16-fp8.png)](16-fp8.png) |
| 3.052 s | 2.613 s | 1.778 s |

| `six-bf16` | `six` |
| :---: | :---: |
| [![A letter by the window · six-bf16 · 43](16-six-bf16.png)](16-six-bf16.png) | [![A letter by the window · six · 43](16-six.png)](16-six.png) |
| 1.824 s | 1.262 s |


## 书店招牌 / Bookstore sign · Seed 42

> 早晨的小书店，木门上只有一块写着「山海书局」的蓝色招牌，正面摄影。

A small bookstore in the morning, photographed head-on. A single blue sign on the wooden door reads 山海书局.

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| [![Bookstore sign · baseline · 42](00-baseline.png)](00-baseline.png) | [![Bookstore sign · compiled · 42](00-compiled.png)](00-compiled.png) | [![Bookstore sign · fp8 · 42](00-fp8.png)](00-fp8.png) |
| 3.030 s | 2.596 s | 1.747 s |

| `six-bf16` | `six` |
| :---: | :---: |
| [![Bookstore sign · six-bf16 · 42](00-six-bf16.png)](00-six-bf16.png) | [![Bookstore sign · six · 42](00-six.png)](00-six.png) |
| 1.813 s | 1.253 s |


## 机械表 / Mechanical watch · Seed 43

> Macro product photo of a mechanical watch, polished steel, thin engraved lines, black velvet.

机械表微距产品照，抛光钢材，精细刻线，黑色天鹅绒。

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| [![Mechanical watch · baseline · 43](15-baseline.png)](15-baseline.png) | [![Mechanical watch · compiled · 43](15-compiled.png)](15-compiled.png) | [![Mechanical watch · fp8 · 43](15-fp8.png)](15-fp8.png) |
| 3.039 s | 2.604 s | 1.761 s |

| `six-bf16` | `six` |
| :---: | :---: |
| [![Mechanical watch · six-bf16 · 43](15-six-bf16.png)](15-six-bf16.png) | [![Mechanical watch · six · 43](15-six.png)](15-six.png) |
| 1.816 s | 1.255 s |


## 红壶与柠檬 / Teapot and lemons · Seed 43

> 一只红色陶壶，左边两颗柠檬，右边一个透明水杯，俯拍白桌面。

Overhead view of a red ceramic teapot on a white table, two lemons to its left and a clear drinking glass to its right.

| `baseline` | `compiled` | `fp8` |
| :---: | :---: | :---: |
| [![Teapot and lemons · baseline · 43](14-baseline.png)](14-baseline.png) | [![Teapot and lemons · compiled · 43](14-compiled.png)](14-compiled.png) | [![Teapot and lemons · fp8 · 43](14-fp8.png)](14-fp8.png) |
| 3.039 s | 2.608 s | 1.762 s |

| `six-bf16` | `six` |
| :---: | :---: |
| [![Teapot and lemons · six-bf16 · 43](14-six-bf16.png)](14-six-bf16.png) | [![Teapot and lemons · six · 43](14-six.png)](14-six.png) |
| 1.818 s | 1.256 s |

提示词要求壶左侧有两颗柠檬。数一数画面中的柠檬，再检查它们相对壶的位置。

The prompt asks for two lemons to the left of the pot. Check the count and the placement separately.
