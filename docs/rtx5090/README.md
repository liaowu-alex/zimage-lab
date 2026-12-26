[简体中文](../../README.md) · [English](../../README.en.md)

# RTX 5090 · 原图对照 / Sample gallery

同一场景的提示词和种子保持不变。窗边的信、书店招牌、机械表和红壶与柠檬各展示五种配置，其余六个场景各展示九步 BF16 原版、九步 FP8 和六步 FP8 三种配置。下方直接展示 1024 × 1024 的原始 PNG。图下为单次请求耗时。每组完整的 30 次请求见[逐张数据](measurements.csv)，[AI 盲评](review.csv)只覆盖达到两秒目标的三组候选。

The prompt and seed stay fixed within each scene. The letter, bookstore sign, watch and teapot each show all five configurations. The other six scenes compare the nine-step BF16 baseline with FP8 at nine and six steps. The images below are native 1024 × 1024 PNGs. Times are individual local HTTP requests. The [measurements](measurements.csv) include all 150 requests. The [AI review](review.csv) covers the three candidates that met the two-second target.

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

## 小提琴手肖像 / Portrait of a violinist · Seed 42

Sample `3`

> Studio portrait of a violinist with curly hair and freckles, soft side light, plain wall.

小提琴手的棚拍肖像，卷发、雀斑，柔和的侧光，背景为素墙。

| `baseline` | `fp8` | `six` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/03-baseline.png" alt="Portrait of a violinist · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/03-fp8.png" alt="Portrait of a violinist · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/03-six.png" alt="Portrait of a violinist · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.029 s | 1.751 s | 1.257 s |

三张都能看清卷发、雀斑和握弓的手指。

Curls, freckles and the fingers holding the bow are clear in all three.

## 编竹篮的双手 / Hands weaving a bamboo basket · Seed 43

Sample `12`

> 一位老人坐在窗边用双手编竹篮，手部特写，自然光，清晰的竹条纹理。

An older person sits by a window weaving a bamboo basket with both hands. Close-up of the hands in natural light, with fine detail in the bamboo strips.

| `baseline` | `fp8` | `six` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/12-baseline.png" alt="Hands weaving a bamboo basket · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/12-fp8.png" alt="Hands weaving a bamboo basket · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/12-six.png" alt="Hands weaving a bamboo basket · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.050 s | 1.764 s | 1.266 s |

原版能看清手指把竹篾压进篮身，九步 FP8 里手中的竹篾像是散开的。

The baseline shows fingers pressing a strip into the weave, while nine-step FP8 shows a loose bundle.

## 雨后夜市 / Night market after the rain · Seed 42

Sample `8`

> 雨后的夜市，白色雨伞下两人相视而笑，远处自行车和灯光倒影，纪实摄影。

Documentary photograph of a night market after the rain. Two people smile at each other under a white umbrella, with bicycles in the distance and lights reflected on the street.

| `baseline` | `fp8` | `six` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/08-baseline.png" alt="Night market after the rain · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/08-fp8.png" alt="Night market after the rain · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/08-six.png" alt="Night market after the rain · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.043 s | 1.762 s | 1.264 s |

三张都保留了伞下两人的对视和笑容，远处的自行车与路面灯影也清晰可见。

All three show the pair smiling at each other, bicycles in the background and reflections on the wet street.

## 雪山日出 / Sunrise in the mountains · Seed 42

Sample `7`

> Snowy mountains at sunrise, a lone green tent far below, fine pine branches in the foreground.

日出时的雪山，远处山下有一顶绿色帐篷，前景是纤细的松枝。

| `baseline` | `fp8` | `six` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/07-baseline.png" alt="Sunrise in the mountains · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/07-fp8.png" alt="Sunrise in the mountains · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/07-six.png" alt="Sunrise in the mountains · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.046 s | 1.764 s | 1.263 s |

原版山顶的晨光比九步 FP8 明显，前景松针比六步 FP8 清晰。

The baseline shows stronger morning light on the peaks than nine-step FP8 and sharper pine needles than six-step FP8.

## 日光下的弧形楼梯 / Sunlit curved staircase · Seed 44

Sample `29`

> Minimalist architectural interior, sunlit curved stairs, smooth gradients and straight railings.

极简建筑室内，阳光照亮弧形楼梯，明暗过渡平滑，栏杆笔直。

| `baseline` | `fp8` | `six` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/29-baseline.png" alt="Sunlit curved staircase · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/29-fp8.png" alt="Sunlit curved staircase · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/29-six.png" alt="Sunlit curved staircase · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.040 s | 1.760 s | 1.255 s |

九步 FP8 的细扶手比原版连贯，但三张都没画出要求的直栏杆。

The thin handrails are easier to trace in nine-step FP8 than in the baseline, but all three miss the requested straight railings.

## 暮色中的咖啡馆橱窗 / Café window at dusk · Seed 42

Sample `1`

> A café window at dusk with the exact lettering "OPEN 7 DAYS", editorial photograph.

暮色中的咖啡馆橱窗，准确写出「OPEN 7 DAYS」，杂志摄影风格。

| `baseline` | `fp8` | `six` |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/01-baseline.png" alt="Café window at dusk · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/01-fp8.png" alt="Café window at dusk · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/01-six.png" alt="Café window at dusk · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.031 s | 1.748 s | 1.250 s |

三张都写对了「OPEN 7 DAYS」，九步 FP8 的右上角多了两行杂字。

All three spell “OPEN 7 DAYS” correctly, but nine-step FP8 adds two stray lines of text at the top right.
