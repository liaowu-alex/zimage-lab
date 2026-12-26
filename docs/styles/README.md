[简体中文](../../README.md) · [English](../../README.en.md) · [RTX 5090 · 150 张原图 / Original benchmark](../rtx5090/)

# 狐狸信使的六种画风 / One fox courier, six styles

同一只狐狸骑车过桥，六条提示词只换画风。先横向对比三种配置，再往下看不同画风。每张都是 RTX 5090 生成的 1024 × 1024 原图，种子固定为 `42`。

The same fox cycles across a bridge in six art styles. Read across each row to compare settings. All 18 images are original 1024 × 1024 outputs from an RTX 5090 with seed `42`.

| 配置 / Configuration | 中位耗时 / Median | ≤ 2 s |
| --- | ---: | ---: |
| BF16 · 9 steps · eager | 3.075 s | 0/6 |
| FP8 · 9 steps · compiled | 1.796 s | 6/6 |
| FP8 · 6 steps · compiled | 1.282 s | 6/6 |

图下标注预热后单次本机 HTTP 请求的耗时。每种配置各跑六张，独立于原来的 150 张实测和盲评。展开每组下方的提示词，或查看[逐张计时与参数](measurements.csv)和[运行环境](environment.txt)。

Times below the images cover one local HTTP request after warm-up. These six runs per setting are separate from the earlier 150-image benchmark and blind review. Expand each prompt below or see the [per-image measurements](measurements.csv) and [environment](environment.txt).

## 00 · 手绘赛璐璐动画 / Hand-drawn cel animation

| BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :---: | :---: | :---: |
| <picture><img src="./00-baseline.png" alt="Fox courier · Hand-drawn cel animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture> | <picture><img src="./00-fp8.png" alt="Fox courier · Hand-drawn cel animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture> | <picture><img src="./00-six.png" alt="Fox courier · Hand-drawn cel animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture> |
| 3.076 s | 1.795 s | 1.282 s |

三张都保留了灯塔和薄荷绿车架。看狐狸的帽檐，颜色从黄色变成青绿，再变成蓝色。

The lighthouse and mint-green frame stay in place. The fox’s visor changes from yellow to teal to blue.

<details>
<summary>查看提示词 / Prompt</summary>

Hand-drawn 2D cel animation still. Crisp ink outlines, expressive eyes, flat colors, hard-edged two-tone shadows, hand-painted background. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 01 · 三维动画 / 3D animation

| BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :---: | :---: | :---: |
| <picture><img src="./01-baseline.png" alt="Fox courier · 3D animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture> | <picture><img src="./01-fp8.png" alt="Fox courier · 3D animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture> | <picture><img src="./01-six.png" alt="Fox courier · 3D animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture> |
| 3.074 s | 1.795 s | 1.280 s |

三张图里，狐狸都朝右骑，太阳都在前轮上方。再看耳朵后面，两张九步图里能看到黄色帽带，六步图里帽带消失了。

The fox rides to the right with the sun above the front wheel in all three images. Both nine-step versions show a yellow strap behind the ear. It disappears at six steps.

<details>
<summary>查看提示词 / Prompt</summary>

Stylized 3D animated feature still. Fluffy individual hairs, rounded shapes, translucent ears, glossy fabric, soft global illumination and a warm rim light. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 02 · 黏土定格动画 / Stop-motion clay animation

| BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :---: | :---: | :---: |
| <picture><img src="./02-baseline.png" alt="Fox courier · Stop-motion clay animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture> | <picture><img src="./02-fp8.png" alt="Fox courier · Stop-motion clay animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture> | <picture><img src="./02-six.png" alt="Fox courier · Stop-motion clay animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture> |
| 3.069 s | 1.803 s | 1.282 s |

两张九步图里都有黄色帽檐，六步图里狐狸没戴帽子。三张图里都能看到石桥表面的凹凸。

The yellow visor appears in both nine-step images. At six steps the fox has no hat. The texture of the stone bridge is visible in all three.

<details>
<summary>查看提示词 / Prompt</summary>

Stop-motion clay animation still. A real miniature set made of plasticine, visible finger marks, tiny handmade props, shallow depth of field. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 03 · 分层剪纸动画 / Layered cut-paper animation

| BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :---: | :---: | :---: |
| <picture><img src="./03-baseline.png" alt="Fox courier · Layered cut-paper animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture> | <picture><img src="./03-fp8.png" alt="Fox courier · Layered cut-paper animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture> | <picture><img src="./03-six.png" alt="Fox courier · Layered cut-paper animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture> |
| 3.086 s | 1.797 s | 1.290 s |

留意右上角。两张九步图像是纸张向上翻起，六步图则留下一个缺口。

Look at the top right. The paper curls back in both nine-step images, while the six-step frame has a notch.

<details>
<summary>查看提示词 / Prompt</summary>

Layered cut-paper animation still. Hand-cut colored paper silhouettes, subtle torn fibers, overlapping layers, small cast shadows, flat graphic shapes. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 04 · 水墨动画 / Chinese ink-wash animation

| BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :---: | :---: | :---: |
| <picture><img src="./04-baseline.png" alt="Fox courier · Chinese ink-wash animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture> | <picture><img src="./04-fp8.png" alt="Fox courier · Chinese ink-wash animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture> | <picture><img src="./04-six.png" alt="Fox courier · Chinese ink-wash animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture> |
| 3.082 s | 1.801 s | 1.287 s |

两张九步图里，狐狸都向左骑。减到六步后，狐狸改向右骑，灯塔却仍在右岸。做连续镜头时，这个变化值得留意。

The fox rides left in both nine-step images and right at six steps. The lighthouse stays on the right bank. That change in direction matters if the shot needs to match the next one.

<details>
<summary>查看提示词 / Prompt</summary>

Chinese ink-wash animation still on rice paper. Black brush contours, diluted ink mountains, pools of vermilion and yellow pigment, generous negative space. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 05 · 16 位像素画 / 16-bit pixel art

| BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :---: | :---: | :---: |
| <picture><img src="./05-baseline.png" alt="Fox courier · 16-bit pixel art · BF16 · 9 steps · eager · RTX 5090" width="320"></picture> | <picture><img src="./05-fp8.png" alt="Fox courier · 16-bit pixel art · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture> | <picture><img src="./05-six.png" alt="Fox courier · 16-bit pixel art · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture> |
| 3.069 s | 1.791 s | 1.274 s |

两张九步图里都有黑色车篮，六步图里车篮消失了。桥拱的轮廓和水面反光也随之变化。

Both nine-step images include a black front basket. It disappears at six steps. The arch of the bridge and the reflections below it also change.

<details>
<summary>查看提示词 / Prompt</summary>

Retro 16-bit pixel art game scene. Large square pixels, sharp stepped outlines, limited colorful palette, dithered shadows, side-scrolling composition. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

[复现用的提示词 / Prompt list](../../scripts/style_prompts.json) · `--styles` 默认运行 10 条，本组取前 6 条。The default suite runs ten prompts. This gallery covers the first six.
