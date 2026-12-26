[简体中文](../../README.md) · [English](../../README.en.md) · [RTX 5090 · 150 张原图 / Original benchmark](../rtx5090/)

# 狐狸信使的六种画风 / One fox courier, six styles

Z-Image-Turbo · 1024 × 1024 · Seed `42` · RTX 4090D 24 GB / RTX 5090 32 GB

每种画风有两行，第一行是 4090D，第二行是 5090。横向看精度和步数，纵向对比两张卡的同参数输出。图片下方是单张耗时，每组预热两次后，从本机发出 HTTP 请求计时到收齐 PNG。

Each style shows the 4090D first and the 5090 second. Read across to compare settings or down to compare GPUs. Each caption times one local HTTP request through the last PNG byte after two warm-up requests.

| 配置 / Profile | 4090D · 中位 / Median | ≤ 2 s | 5090 · 中位 / Median | ≤ 2 s |
| --- | ---: | ---: | ---: | ---: |
| BF16 · 9 steps · eager | 5.183 s | 0/6 | 3.075 s | 0/6 |
| FP8 · 9 steps · compiled | 2.753 s | 0/6 | 1.796 s | 6/6 |
| FP8 · 6 steps · compiled | 1.959 s | 5/6 | 1.282 s | 6/6 |

36 张原图单独统计，未计入之前的 150 张或盲评。

Each GPU ran the same six prompts once per profile. This 36-image study is separate from the 150-image benchmark and blind review.

**RTX 4090D**　[逐张计时 / Timings](rtx-4090d/measurements.csv) · [环境与预热 / Environment and warm-up](rtx-4090d/environment.txt)

**RTX 5090**　[逐张计时 / Timings](measurements.csv) · [运行环境 / Environment](environment.txt)

## 00 · 手绘赛璐璐动画 / Hand-drawn cel animation

| GPU | BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :--- | :---: | :---: | :---: |
| **4090D** | <picture><img src="./rtx-4090d/00-baseline.png" alt="Fox courier · Hand-drawn cel animation · BF16 · 9 steps · eager · RTX 4090D" width="320"></picture><br>5.163 s | <picture><img src="./rtx-4090d/00-fp8.png" alt="Fox courier · Hand-drawn cel animation · FP8 · 9 steps · compiled · RTX 4090D" width="320"></picture><br>2.780 s | <picture><img src="./rtx-4090d/00-six.png" alt="Fox courier · Hand-drawn cel animation · FP8 · 6 steps · compiled · RTX 4090D" width="320"></picture><br>2.002 s |
| **5090** | <picture><img src="./00-baseline.png" alt="Fox courier · Hand-drawn cel animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture><br>3.076 s | <picture><img src="./00-fp8.png" alt="Fox courier · Hand-drawn cel animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture><br>1.795 s | <picture><img src="./00-six.png" alt="Fox courier · Hand-drawn cel animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture><br>1.282 s |

**RTX 5090**　三张都保留了灯塔和薄荷绿车架。看狐狸的帽檐，颜色从黄色变成青绿，再变成蓝色。

**RTX 5090**　The lighthouse and mint-green frame stay in place. The fox’s visor changes from yellow to teal to blue.

<details>
<summary>查看提示词 / Prompt</summary>

Hand-drawn 2D cel animation still. Crisp ink outlines, expressive eyes, flat colors, hard-edged two-tone shadows, hand-painted background. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 01 · 三维动画 / 3D animation

| GPU | BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :--- | :---: | :---: | :---: |
| **4090D** | <picture><img src="./rtx-4090d/01-baseline.png" alt="Fox courier · 3D animation · BF16 · 9 steps · eager · RTX 4090D" width="320"></picture><br>5.150 s | <picture><img src="./rtx-4090d/01-fp8.png" alt="Fox courier · 3D animation · FP8 · 9 steps · compiled · RTX 4090D" width="320"></picture><br>2.748 s | <picture><img src="./rtx-4090d/01-six.png" alt="Fox courier · 3D animation · FP8 · 6 steps · compiled · RTX 4090D" width="320"></picture><br>1.985 s |
| **5090** | <picture><img src="./01-baseline.png" alt="Fox courier · 3D animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture><br>3.074 s | <picture><img src="./01-fp8.png" alt="Fox courier · 3D animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture><br>1.795 s | <picture><img src="./01-six.png" alt="Fox courier · 3D animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture><br>1.280 s |

**FP8 · 9 步**　两张图的灯塔都在左边。4090D 生成的狐狸朝左，5090 生成的狐狸朝右，前轮上方还能看到落日。

**FP8 · 9 steps**　The lighthouse stays on the left. The fox faces left on the 4090D and right on the 5090, where the sun appears above the front wheel.

<details>
<summary>查看提示词 / Prompt</summary>

Stylized 3D animated feature still. Fluffy individual hairs, rounded shapes, translucent ears, glossy fabric, soft global illumination and a warm rim light. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 02 · 黏土定格动画 / Stop-motion clay animation

| GPU | BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :--- | :---: | :---: | :---: |
| **4090D** | <picture><img src="./rtx-4090d/02-baseline.png" alt="Fox courier · Stop-motion clay animation · BF16 · 9 steps · eager · RTX 4090D" width="320"></picture><br>5.184 s | <picture><img src="./rtx-4090d/02-fp8.png" alt="Fox courier · Stop-motion clay animation · FP8 · 9 steps · compiled · RTX 4090D" width="320"></picture><br>2.790 s | <picture><img src="./rtx-4090d/02-six.png" alt="Fox courier · Stop-motion clay animation · FP8 · 6 steps · compiled · RTX 4090D" width="320"></picture><br>1.980 s |
| **5090** | <picture><img src="./02-baseline.png" alt="Fox courier · Stop-motion clay animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture><br>3.069 s | <picture><img src="./02-fp8.png" alt="Fox courier · Stop-motion clay animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture><br>1.803 s | <picture><img src="./02-six.png" alt="Fox courier · Stop-motion clay animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture><br>1.282 s |

**BF16 · 9 步**　两只狐狸都向左骑。看蓝色的包，4090D 画的是斜挎包，5090 画的是双肩包。

**BF16 · 9 steps**　Both foxes ride left. Look at the blue bag. The 4090D image shows a satchel and the 5090 image shows a backpack.

<details>
<summary>查看提示词 / Prompt</summary>

Stop-motion clay animation still. A real miniature set made of plasticine, visible finger marks, tiny handmade props, shallow depth of field. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 03 · 分层剪纸动画 / Layered cut-paper animation

| GPU | BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :--- | :---: | :---: | :---: |
| **4090D** | <picture><img src="./rtx-4090d/03-baseline.png" alt="Fox courier · Layered cut-paper animation · BF16 · 9 steps · eager · RTX 4090D" width="320"></picture><br>5.181 s | <picture><img src="./rtx-4090d/03-fp8.png" alt="Fox courier · Layered cut-paper animation · FP8 · 9 steps · compiled · RTX 4090D" width="320"></picture><br>2.758 s | <picture><img src="./rtx-4090d/03-six.png" alt="Fox courier · Layered cut-paper animation · FP8 · 6 steps · compiled · RTX 4090D" width="320"></picture><br>1.938 s |
| **5090** | <picture><img src="./03-baseline.png" alt="Fox courier · Layered cut-paper animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture><br>3.086 s | <picture><img src="./03-fp8.png" alt="Fox courier · Layered cut-paper animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture><br>1.797 s | <picture><img src="./03-six.png" alt="Fox courier · Layered cut-paper animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture><br>1.290 s |

**RTX 5090**　留意右上角。两张九步图像是纸张向上翻起，六步图则留下一个缺口。

**RTX 5090**　Look at the top right. The paper curls back in both nine-step images, while the six-step frame has a notch.

<details>
<summary>查看提示词 / Prompt</summary>

Layered cut-paper animation still. Hand-cut colored paper silhouettes, subtle torn fibers, overlapping layers, small cast shadows, flat graphic shapes. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 04 · 水墨动画 / Chinese ink-wash animation

| GPU | BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :--- | :---: | :---: | :---: |
| **4090D** | <picture><img src="./rtx-4090d/04-baseline.png" alt="Fox courier · Chinese ink-wash animation · BF16 · 9 steps · eager · RTX 4090D" width="320"></picture><br>5.191 s | <picture><img src="./rtx-4090d/04-fp8.png" alt="Fox courier · Chinese ink-wash animation · FP8 · 9 steps · compiled · RTX 4090D" width="320"></picture><br>2.685 s | <picture><img src="./rtx-4090d/04-six.png" alt="Fox courier · Chinese ink-wash animation · FP8 · 6 steps · compiled · RTX 4090D" width="320"></picture><br>1.922 s |
| **5090** | <picture><img src="./04-baseline.png" alt="Fox courier · Chinese ink-wash animation · BF16 · 9 steps · eager · RTX 5090" width="320"></picture><br>3.082 s | <picture><img src="./04-fp8.png" alt="Fox courier · Chinese ink-wash animation · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture><br>1.801 s | <picture><img src="./04-six.png" alt="Fox courier · Chinese ink-wash animation · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture><br>1.287 s |

**FP8 · 6 步**　狐狸的骑行方向和灯塔的位置都换了。做连续镜头时，即使固定种子，换机器后也要重新检查构图。

**FP8 · 6 steps**　Both the direction of travel and the position of the lighthouse change. For a sequence of shots, recheck continuity after switching machines, even with a fixed seed.

<details>
<summary>查看提示词 / Prompt</summary>

Chinese ink-wash animation still on rice paper. Black brush contours, diluted ink mountains, pools of vermilion and yellow pigment, generous negative space. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

## 05 · 16 位像素画 / 16-bit pixel art

| GPU | BF16 · 9 steps | FP8 · 9 steps | FP8 · 6 steps |
| :--- | :---: | :---: | :---: |
| **4090D** | <picture><img src="./rtx-4090d/05-baseline.png" alt="Fox courier · 16-bit pixel art · BF16 · 9 steps · eager · RTX 4090D" width="320"></picture><br>5.193 s | <picture><img src="./rtx-4090d/05-fp8.png" alt="Fox courier · 16-bit pixel art · FP8 · 9 steps · compiled · RTX 4090D" width="320"></picture><br>2.656 s | <picture><img src="./rtx-4090d/05-six.png" alt="Fox courier · 16-bit pixel art · FP8 · 6 steps · compiled · RTX 4090D" width="320"></picture><br>1.903 s |
| **5090** | <picture><img src="./05-baseline.png" alt="Fox courier · 16-bit pixel art · BF16 · 9 steps · eager · RTX 5090" width="320"></picture><br>3.069 s | <picture><img src="./05-fp8.png" alt="Fox courier · 16-bit pixel art · FP8 · 9 steps · compiled · RTX 5090" width="320"></picture><br>1.791 s | <picture><img src="./05-six.png" alt="Fox courier · 16-bit pixel art · FP8 · 6 steps · compiled · RTX 5090" width="320"></picture><br>1.274 s |

**RTX 5090**　两张九步图里都有黑色车篮，六步图里车篮消失了。桥拱的轮廓和水面反光也随之变化。

**RTX 5090**　Both nine-step images include a black front basket. It disappears at six steps. The arch of the bridge and the reflections below it also change.

<details>
<summary>查看提示词 / Prompt</summary>

Retro 16-bit pixel art game scene. Large square pixels, sharp stepped outlines, limited colorful palette, dithered shadows, side-scrolling composition. A small red fox courier wearing a yellow raincoat and a blue satchel, riding a mint green bicycle across a stone bridge over a canal, side view. A lighthouse and pink sunset behind it. Full bicycle and both wheels in frame. No text.

</details>

[复现用的提示词 / Prompt list](../../scripts/style_prompts.json) · `--styles` 默认运行 10 条，本组取前 6 条。The default suite runs ten prompts. This gallery covers the first six.
