[简体中文](README.md) · **English**

# Z-Image Lab

<picture><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python"></picture>
<picture><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></picture>
<picture><img src="https://img.shields.io/badge/RTX_5090-168_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 5090"></picture>
<picture><img src="https://img.shields.io/badge/RTX_4090D-18_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 4090D"></picture>
<picture><img src="https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6" alt="LoRA"></picture>

**Z-Image Lab helps creators and developers run, tune and benchmark [Tongyi Z-Image](https://github.com/Tongyi-MAI/Z-Image) on a single NVIDIA GPU.** Generate images locally, [train a style LoRA on Z-Image Base](docs/lora.md), or serve Z-Image-Turbo through a local HTTP API. Replay the same prompts and seeds to see how a change affects latency, memory and image detail.

A cover designer may try a dozen compositions before choosing one. Saving a second per render matters, but a sheet of paper turning into an envelope can mean another round of edits. We wanted to know **whether a local application could return a usable, native 1024 × 1024 image in two seconds while keeping all nine sampling steps**.

On one RTX 5090, compilation and dynamic FP8 cut median latency from **3.044 s to 1.763 s** at nine steps. All 30 requests finished within two seconds after warm-up. In a blind AI review, the FP8 image won two of the 30 pairs and tied in usable quality in 22 more. Check critical details before using a render in production.

In a separate six-style test, the RTX 4090D took a median of **2.753 s** at nine FP8 steps and **1.959 s** at six.

[Optimizations](#what-we-changed) · [Performance](#rtx-5090-benchmark) · [Sample images](#what-changes-in-the-image) · [4090D vs 5090](#rtx-4090d-vs-rtx-5090) · [Other GPUs](#what-to-expect-on-other-gpus) · [Run locally](#run-on-your-gpu)

## Our RTX 5090 test · Watercolor · A letter by the window · Seed 43

> Blue watercolor novel cover. A white-haired boy writes a letter by the window. Leave the top right clear. No text.

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-baseline.png" alt="A letter by the window · 43 · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-fp8.png" alt="A letter by the window · 43 · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watercolor/16-six.png" alt="A letter by the window · 43 · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.052 s | 1.778 s | 1.262 s |

Both FP8 images leave space at the top right. At nine steps the boy holds a sheet of paper. At six, he holds an envelope with a yellow seal.

## What we changed

BF16 is the 16-bit reference precision. Dynamic FP8 uses 8-bit values for selected operations. The step count controls how often the network denoises the image. We first held the step count at nine to test precision, then reduced it to six.

| Problem | Implementation | Trade-off |
| --- | --- | --- |
| Reloading the model on every invocation | Keep the weights in a [local service](使用文档.md) and warm it up before accepting requests | Subsequent requests reuse the model. Idle workers still occupy GPU memory. |
| The same network blocks run at every step | Use real-valued rotary embeddings, keep the attention mask and compile the [repeated Transformer blocks](app/inference.py) | The first compilation takes time. Repeated requests at the same size benefit most. |
| Matrix operations consume GPU memory | Apply TorchAO dynamic FP8 to [eligible attention and feed-forward linear layers](app/accelerate.py). Keep the text encoder and native VAE at their original precision. | Requires compatible hardware and kernels. Fine lettering and texture can change. |
| Exploring many compositions | Lower the step count from nine to six at the same precision | Fewer denoising operations can change objects in the scene. Peak memory stayed the same in this test. |

All five runs used the same Turbo weights, native tiled VAE decoding and SDPA. Upscaling, LoRA and TensorRT were off. An early trial with `reduce-overhead` failed when a later CUDA Graphs invocation overwrote a previous output. We reran the tests with `default` compilation. [Implementation and run notes](docs/verification.md#rtx-5090-单卡实测)

## RTX 5090 benchmark

**Environment**　One RTX 5090 32 GB, driver 595.71.05, Python 3.12, PyTorch 2.11.0+cu128, TorchAO 0.17.0+cu128 and Diffusers 0.38.0. After each service was ready, we sent two extra warm-up requests, then ran ten English and Chinese prompts with three seeds each, one image at a time. All 150 timed requests succeeded.

| Configuration | P50 (s) | P95 (s) | Max (s) | ≤ 2 s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 · 9 steps · eager | 3.044 | 3.062 | 3.070 | 0/30 | 22,189 |
| BF16 · 9 steps · compiled | 2.608 | 2.622 | 2.624 | 0/30 | 22,189 |
| Dynamic FP8 · 9 steps · compiled | 1.763 | 1.778 | 1.779 | 30/30 | 16,387 |
| BF16 · 6 steps · compiled | 1.821 | 1.830 | 1.831 | 30/30 | 22,189 |
| Dynamic FP8 · 6 steps · compiled | 1.262 | 1.273 | 1.274 | 30/30 | 16,387 |

**How much did each change save?** Each row compares medians for the same 30 inputs. The percentages use different starting points and do not add up. [Recalculate from the CSV without a GPU](docs/verification.md#怎么复算每项优化的收益)

| Held constant | Change | P50 before → after | Latency reduction |
| --- | --- | ---: | ---: |
| BF16, 9 steps | Enable the compiled path | 3.044 → 2.608 s | 14.3% |
| Compiled, 9 steps | BF16 → dynamic FP8 | 2.608 → 1.763 s | 32.4% |
| Compiled, 6 steps | BF16 → dynamic FP8 | 1.821 → 1.262 s | 30.7% |
| Compiled, BF16 | 9 steps → 6 steps | 2.608 → 1.821 s | 30.2% |
| Compiled, dynamic FP8 | 9 steps → 6 steps | 1.763 → 1.262 s | 28.4% |

**Choosing a configuration**　Start with **nine-step dynamic FP8**. It cut median latency by 42.1% and peak allocated memory by 5,802 MiB relative to the baseline. For drafts, **six-step dynamic FP8** cut the sum of 30 request times from 52.88 s at nine steps to 37.81 s. If FP8 is unavailable and you have enough memory, try **six-step compiled BF16**. Keep **nine-step eager BF16** as a reference for text and product details.

**What counts toward two seconds?** We timed each local HTTP request through the last byte of the PNG, including inference, VAE decoding, PNG encoding and transfer. P50 is the median and P95 is the 29th of 30 sorted times. Peak memory measures PyTorch allocations during a request. Loading, initial compilation, warm-up, file checks and disk writes are separate. For example, the service for the nine-step FP8 run spent about 65 s on its internal six-step warm-up alone. Measure cold starts and concurrent traffic separately.

Steps here refer to the pipeline argument. The [official Diffusers example](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) passes 9, which results in eight denoiser forward passes. [Per-image measurements](docs/rtx5090/measurements.csv) · [Timing method](docs/benchmark.md)

## What changes in the image?

Each row uses the same prompt and seed. The two FP8 images differ only in step count. Times below each image are for individual requests.

### Portrait · Violinist · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/violinist/03-baseline.png" alt="Violinist · 42 · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/violinist/03-fp8.png" alt="Violinist · 42 · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/violinist/03-six.png" alt="Violinist · 42 · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.029 s | 1.751 s | 1.257 s |

Curls and freckles remain visible across the row. The fingers on the bow are distinct in all three images.

### Street photography · Night market after the rain · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/night-market/08-baseline.png" alt="Night market after the rain · 42 · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/night-market/08-fp8.png" alt="Night market after the rain · 42 · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/night-market/08-six.png" alt="Night market after the rain · 42 · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.043 s | 1.762 s | 1.264 s |

The pair keep their eye contact and smiles in all three images. Bicycles and reflections on the wet street remain visible in the background.

### Landscape · Sunrise in the mountains · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/mountains/07-baseline.png" alt="Sunrise in the mountains · 42 · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/mountains/07-fp8.png" alt="Sunrise in the mountains · 42 · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/mountains/07-six.png" alt="Sunrise in the mountains · 42 · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.046 s | 1.764 s | 1.263 s |

The peak catches more light in the BF16 image. Look at the pine needles in the foreground to see where six-step FP8 loses detail.

### Product detail · Mechanical watch · Seed 43

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watch/15-baseline.png" alt="Mechanical watch · 43 · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watch/15-fp8.png" alt="Mechanical watch · 43 · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@a32ccd4d8031bcac90f43c2c2becb8c6ac3ebd8d/docs/rtx5090/watch/15-six.png" alt="Mechanical watch · 43 · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.039 s | 1.761 s | 1.255 s |

Lettering on the dial runs together in both FP8 images. For product shots, zoom in to check the lettering and minute marks.

**[See more comparisons →](docs/rtx5090/)** Browse 150 original PNGs in 10 scene folders, including storefronts, basket weaving and architecture. Each folder covers three seeds and five configurations.

### Blind pair review

Each of the three configurations that met the latency target was paired with nine-step eager BF16. We matched prompts and seeds and randomized which side held the reference. An AI reviewer saw only the prompt and two original images and cast one vote per pair.

| Compared with eager BF16 at 9 steps | Candidate wins | Usable tie | Baseline wins | Both unusable |
| --- | ---: | ---: | ---: | ---: |
| FP8 · 9 steps | 2 | 22 | 3 | 3 |
| BF16 · 6 steps | 0 | 23 | 2 | 5 |
| FP8 · 6 steps | 2 | 19 | 4 | 5 |

All nine pairs for the violinist and all nine for the night market were usable ties. For the watch at seed 43, the baseline won all three comparisons. For the teapot at seed 43, the baseline and all three candidates drew three lemons when the prompt asked for two.

These 90 votes help flag defects for human review. They do not directly compare six-step FP8 against nine-step FP8. None of the candidates passed the [strict quality checks](docs/benchmark.md#5-如实报告结论). [Review records](docs/rtx5090/review.csv)

## RTX 4090D vs RTX 5090

**Can nine steps finish in two seconds?** With compiled dynamic FP8, all six images on the 5090 met the target. All six on the 4090D took longer. At six steps, the 4090D reached a median of **1.959 s**. Five of six images met the target, with the slowest taking 2.002 s.

We tested Z-Image-Turbo on two machines. One had a single RTX 4090D (24 GB) and the other a single RTX 5090 (32 GB). The same fox courier cycles across a bridge in six styles at seed `42` and native 1024 × 1024. We ran each prompt once per configuration on each card. These 36 images are separate from the earlier 150-image benchmark and blind review.

| Profile | GPU | Median | Range | ≤ 2 s | Peak allocated VRAM |
|---|---|---:|---:|---:|---:|
| BF16 · 9 steps | RTX 4090D | **5.183 s** | 5.150–5.193 s | 0/6 | 22,017 MiB |
| BF16 · 9 steps | RTX 5090 | **3.075 s** | 3.069–3.086 s | 0/6 | 22,190 MiB |
| FP8 · 9 steps | RTX 4090D | **2.753 s** | 2.656–2.790 s | 0/6 | 16,280 MiB |
| FP8 · 9 steps | RTX 5090 | **1.796 s** | 1.791–1.803 s | 6/6 | 16,387 MiB |
| FP8 · 6 steps | RTX 4090D | **1.959 s** | 1.903–2.002 s | 5/6 | 16,280 MiB |
| FP8 · 6 steps | RTX 5090 | **1.282 s** | 1.274–1.290 s | 6/6 | 16,387 MiB |

BF16 ran without compilation. Dynamic FP8 used `torch.compile` in `default` mode. After two warm-up requests per profile, we timed each local HTTP request through the last PNG byte. On the 4090D, the first nine-step FP8 run took an additional **210.3 s** from model load completion to service readiness. The table excludes that wait.

[4090D timings](docs/styles/rtx-4090d/measurements.csv) · [4090D environment and warm-up](docs/styles/rtx-4090d/environment.txt) · [5090 timings](docs/styles/measurements.csv) · [5090 environment](docs/styles/environment.txt)

### Clay animation · BF16 · 9 steps

| RTX 4090D · 5.184 s | RTX 5090 · 3.069 s |
| :---: | :---: |
| <picture><img src="docs/styles/rtx-4090d/02-baseline.png" alt="Fox courier · Clay animation · BF16 · 9 steps · RTX 4090D" width="420"></picture> | <picture><img src="docs/styles/02-baseline.png" alt="Fox courier · Clay animation · BF16 · 9 steps · RTX 5090" width="420"></picture> |

Both foxes ride left. Look at the blue bag. The 4090D image shows a satchel and the 5090 image shows a backpack.

### 3D animation · FP8 · 9 steps

| RTX 4090D · 2.748 s | RTX 5090 · 1.795 s |
| :---: | :---: |
| <picture><img src="docs/styles/rtx-4090d/01-fp8.png" alt="Fox courier · 3D animation · FP8 · 9 steps · RTX 4090D" width="420"></picture> | <picture><img src="docs/styles/01-fp8.png" alt="Fox courier · 3D animation · FP8 · 9 steps · RTX 5090" width="420"></picture> |

The lighthouse stays on the left. The fox faces left on the 4090D and right on the 5090, where the sun appears above the front wheel.

### Chinese ink wash · FP8 · 6 steps

| RTX 4090D · 1.922 s | RTX 5090 · 1.287 s |
| :---: | :---: |
| <picture><img src="docs/styles/rtx-4090d/04-six.png" alt="Fox courier · Chinese ink wash · FP8 · 6 steps · RTX 4090D" width="420"></picture> | <picture><img src="docs/styles/04-six.png" alt="Fox courier · Chinese ink wash · FP8 · 6 steps · RTX 5090" width="420"></picture> |

Both the direction of travel and the position of the lighthouse change. For a sequence of shots, recheck continuity after switching machines, even with a fixed seed.

**[All 36 originals, prompts and timings →](docs/styles/)** The gallery also includes cel animation, cut paper and pixel art.

## What to expect on other GPUs

**Choosing a GPU**　For a two-second target at nine steps after warm-up, the 5090 is the stronger choice here. On a 4090D, try six steps for previews and inspect the details. Drivers and memory settings differed between the two machines, and each result covers only six prompts.

**Earlier project results**　The [v1.2.0 notes](docs/verification.md#其他显卡的记录) report about 5.8 s at eight steps and 4.7 s at six steps on an RTX 4090 with FP8 at 1024 × 1024. The notes include no original images or per-request timings. We have no completed run of this release on the standard RTX 4090. The RTX 4090D results above apply only to that model.

### Independent benchmarks · Z-Image-Turbo

For a visual comparison, see Comfy Workflow’s [same-prompt, same-seed examples](https://www.youtube.com/watch?v=ALEDES9IkOs&t=182s) and [timings across three cards](https://www.youtube.com/watch?v=ALEDES9IkOs&t=194s). At 1024 × 1024 and eight steps, the author reports roughly 21 s on the 3060, 3.8 s on the 4090 and 2.9 s on the 5090 after warm-up.

The independent tests below used 1024 × 1024 except on the 4060. Compare times within each study. Precision, memory management and timing boundaries vary across sources.

| GPU | Test setup | Time per image | Source |
| --- | --- | --- | --- |
| RTX 4090 · 24 GB | BF16, 9 steps, text encoding through VAE decode to an in-memory image | **4.50 s**, median of 3 runs with 10 timed images each | [ModelsThatRun · 14 examples](https://modelsthatrun.dev/models/z-image/) |
| RTX 3090 · 24 GB | ComfyUI, BF16, 8 steps, cached prompt encoding | **7.2 s**, median of 3 warm runs | [InsiderLLM](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/) |
| RTX 3060 · 12 GB | Same setup, with some weights streamed from system RAM | **19.4 s**, median of 3 warm runs | [InsiderLLM](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/) |
| RTX 3060 · 12 GB | INT8 ConvRot, 9 steps, CFG 1, seed 42 | **21.6 s** mean | [MediaPixel · portraits, street scenes and products](https://games.mediapixel.kr/blog/qwen-image-2-1-vs-image-models-rtx-3060-12gb) |
| RTX 4060 · 8 GB | **784 × 1296**, 9 steps, CFG 2.5, 5 images per FP8 mode | **43.3 s** mean with E4M3FN, **30.8 s** with fast | [rehiro · portrait format](https://note.com/re_76enree4/n/ndc309cc95038) |
| RTX 2060 · 6 GB | ComfyUI, 32 GB system RAM, two sets of weights | About **48.7–50.4 s** with BF16 weights, **36.4–38.1 s** with Q4_K_M | [Low VRAM Lab · sample from each format](https://note.com/lowvramlab/n/n2564b6aa5b8f) |
| RTX 5080 · 16 GB | ComfyUI, 8 steps, 2 warm runs per configuration | BF16 took 8.72 / 5.93 s. INT8 with a mixed FP8 text encoder took 3.03 / 3.05 s. | [spareilleux · same-seed comparison](https://spareilleux.github.io/learn/comfyui/08-recent-models-quantization/) |

In the [14 examples from the 4090](https://modelsthatrun.dev/models/z-image/), the watercolor lighthouse shows the texture of the paper, but the watch has an invented brand name despite a request for a plain dial. For product shots, check every letter.

### Independent samples · The fisherman on a 3060 and a 3090

Compare cell **A7** in each sheet. Both thumbnails show nearly the same composition, with a fisherman mending a net and a blue boat to his left. The sheets show the first timed image for each configuration. The table reports the median of three runs.

| [RTX 3060](https://github.com/msb-msb/insiderllm-bench-results/tree/bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/rushuna-2026-12-01) · Row 4, column 1 | [RTX 3090](https://github.com/msb-msb/insiderllm-bench-results/tree/bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/tamanna-2026-11-30) · Row 4, column 4 |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/msb-msb/insiderllm-bench-results@bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/rushuna-2026-12-01/contact-sheet-scored0.png" alt="InsiderLLM RTX 3060 contact sheet with Z-Image-Turbo in cell A7" width="440"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/msb-msb/insiderllm-bench-results@bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11/tamanna-2026-11-30/contact-sheet-scored0.png" alt="InsiderLLM RTX 3090 contact sheet with Z-Image-Turbo in cell A7" width="440"></picture> |

<sub>Unmodified contact sheets by <a href="https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/">InsiderLLM</a> · <a href="https://github.com/msb-msb/insiderllm-bench-results/tree/bb1ae067d7ef8c942c1ef6e0265216ae474130a6/image-gen-comfyui-2026-11">Original records</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.</sub>

### Community examples · Three styles

These images come from a separate Z-Image-Turbo collection. They illustrate different styles and were never part of the benchmarks or our blind review.

| [Steampunk · Mechanical fish](https://github.com/camenduru/awesome-z-image-turbo#cases-64) | [Ad design · Coffee bean planet](https://github.com/camenduru/awesome-z-image-turbo#cases-100) | [Film photography · Floating island](https://github.com/camenduru/awesome-z-image-turbo#cases-30) |
| :---: | :---: | :---: |
| <picture><img src="https://github.com/user-attachments/assets/bdda207a-9751-428c-a2ed-fd214efec8fd" alt="Steampunk mechanical fish with brass gears" width="300"></picture> | <picture><img src="https://github.com/user-attachments/assets/a2ccbace-ecc2-48a0-9453-d437953079e4" alt="Coffee bean planet with hand-drawn details" width="300"></picture> | <picture><img src="https://github.com/user-attachments/assets/bc214ea5-f6bf-4a48-83be-1f051139919a" alt="A floating city above the clouds in a film-style image" width="300"></picture> |
| Inspect the gears and brass texture | Look at how the drawing meets the coffee bean | Compare the layers of buildings and clouds |

<sub>Images © 2025 <a href="https://github.com/camenduru">@camenduru</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, unmodified. Prompts from left to right by <a href="https://github.com/f-is-h">@f-is-h</a>, <a href="https://x.com/azed_ai">@azed_ai</a> and <a href="https://x.com/dotey">@dotey</a>.</sub>

### Can I run this on my GPU?

- **RTX 4090 / 3090**　The main engine requires native BF16. Dynamic FP8 also requires [compute capability](https://developer.nvidia.com/cuda/gpus) 8.9 or higher. Try nine-step dynamic FP8 on the 4090 or BF16 on the 3090. Check that a single image fits before starting the service.
- **16 GB or less**　Our dynamic FP8 run peaked at 16,387 MiB, slightly above 16 GiB before driver overhead. The public 3060 and 4060 results depend on their respective workflows. On cards with native BF16, try the 768-pixel probe below or evaluate [GGUF](docs/quantization.md#gguf) separately. Reducing steps cannot fix an out-of-memory error while loading weights.
- **RTX 2060**　BF16 in the public test describes the weight format. The 2060 lacks native BF16 and fails this project's [main engine check](app/inference.py). See the ComfyUI example above for a 6 GB workflow.

## Run on your GPU

### 1. Install the project and download the model

Use Linux, Python 3.11 or 3.12, a GPU with native BF16 support and a driver compatible with CUDA 12.8. Start in a clean environment. No Docker setup is required. If you already have the [Turbo weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), set `ZIMAGE_MODEL_DIR` to the parent of your `zimage-turbo` directory and skip the last line.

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

### 2. Choose a precision and check your setup

**Dynamic FP8** uses the original Turbo weights. It requires compute capability 8.9 or higher and enough GPU memory.

```bash
python -m pip install 'torchao==0.17.0+cu128' --index-url https://download.pytorch.org/whl/cu128
export ZIMAGE_PRECISION=fp8-dynamic
```

**For BF16 only**, skip the two lines above and run `export ZIMAGE_PRECISION=bf16` instead. With your precision selected, run the following in the same terminal.

```bash
export ZIMAGE_MODE=single ZIMAGE_ATTENTION=sdpa ZIMAGE_VAE_TILING=1
python -m zimage doctor --model zimage-turbo --serve
```

`doctor` checks packages, the GPU and model files without loading the weights. Resolve any errors before continuing.

<details>
<summary>Low on memory or only need one image? Try 768 × 768 first</summary>

```bash
python -m zimage generate --model zimage-turbo --precision "$ZIMAGE_PRECISION" \
  --compile off --width 768 --height 768 --steps 9 --seed 43 \
  --prompt '蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。' \
  --output runs/probe-768.png
```

Check `runs/probe-768.png` and the matching JSON settings file. This command exits after one render. If it succeeds, try `1024` for both dimensions with a new filename. A smaller image can reduce activation memory, but the weights still have to fit. The service warms up at 1024 × 1024 even if the client later requests smaller images.

</details>

### 3. Start the local service

Run this in terminal A and leave it open. To start the eager BF16 reference instead, set `ZIMAGE_PRECISION=bf16` and change `--compile default` to `--compile off`.

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage serve --model zimage-turbo --precision "$ZIMAGE_PRECISION" \
  --compile default --host 127.0.0.1 --port 2028
```

In terminal B, go to the same `zimage-lab` directory and check readiness.

```bash
source .venv/bin/activate
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
curl --noproxy '*' -fsS http://127.0.0.1:2028/ready
```

Continue when the response includes `"ready":true`. For HTTP 503, check [service health](http://127.0.0.1:2028/health). Wait for warm-up to finish or check the logs in terminal A if the status is `failed`. If you enabled authentication, export the same `ZIMAGE_API_KEY` in both terminals.

### 4. Generate your first matched pair

In terminal B, send two requests with the exact Chinese prompt and seed from the watercolor example. **Turbo defaults to six steps. Pass `steps` in each request to select nine.**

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

Compare `runs/cover-9.png` and `runs/cover-6.png`. With the recommended settings, the first line should include `fp8-dynamic default 9 1024x1024`. Save any images you want to keep before rerunning the example, which overwrites these two files. Your application can make the same `POST /generate` request to receive one PNG per call. [API parameters and errors](使用文档.md#调用-api)

### 5. Measure your own GPU

One image checks that everything works. For a meaningful comparison, run these commands in terminal B. Each step count gets two warm-ups and 30 timed images. The last command pairs the images by prompt and seed and randomizes their positions for blind review.

```bash
python -m zimage benchmark --url http://127.0.0.1:2028 \
  --suite --steps 9 --out runs/nine
python -m zimage benchmark --url http://127.0.0.1:2028 \
  --suite --steps 6 --out runs/six
python -m zimage compare runs/nine runs/six --out runs/steps-review
```

Open `runs/steps-review/index.html` and pick the better images before opening `runs/nine/report.json` and `runs/six/report.json`. Compare `p50` and `p95` under `summary["1024x1024"]`. To match the latency target, look for `within_2s` of 30, `failed` of 0 and no warm-up errors.

If signs, fingers or product details suffer at six steps, keep nine steps or check the BF16 reference. Press **Ctrl+C** in terminal A to release the GPU. Use fresh output directories for each new run.

<details>
<summary>Reproduce all five configurations or run the six-style experiment</summary>

Stop the persistent service first. The full comparison needs enough memory for nine-step BF16 and a working TorchAO installation. It adds the baseline automatically and starts a separate temporary service for each configuration.

```bash
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage experiment --profiles compiled fp8 six six-bf16 \
  --compile default --run --out runs/full
```

Check `runs/full/summary.json` and `runs/full/review-fp8/index.html`. For BF16 only, replace the four names after `--profiles` with `compiled six-bf16`. That run needs no TorchAO. Omit `--run` to preview the plan. If only FP8 fits, use `benchmark` above. The full comparison stops when the BF16 baseline fails.

The optional [style prompts](scripts/style_prompts.json) keep a fox cycling across a bridge at seed 42 while changing the medium to cel animation, 3D, clay, cut paper, ink wash and pixel art. Four more prompts cover portraits and locations. The command below runs all ten prompts by default. Our [six-style gallery](docs/styles/) uses only the first six.

```bash
python -m zimage experiment --styles --run --out runs/styles
```

</details>

## Guides

| Task | Detailed guides in Chinese |
| --- | --- |
| Deployment | [Local models and generation](docs/deploy.md) · [HTTP API](使用文档.md) |
| Quantization | [BF16, dynamic FP8, pre-quantized FP8 and GGUF](docs/quantization.md) |
| Fine-tuning | [Train a Z-Image Base style LoRA on your illustrations](docs/lora.md) |
| Acceleration | [Compare compilation, precision, fewer steps and two-step distillation](docs/acceleration.md) |
| Evaluation | [Review matched images and report latency and failures](docs/benchmark.md) |

The quick start skips both image galleries. To download the originals, run `git sparse-checkout add docs/rtx5090 docs/styles` in the repository. Download model weights separately. The Turbo results above do not cover Base LoRA training or two-step NitroFusion2 inference.

[Changelog](CHANGELOG.md) · [Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [Third-party notices](THIRD_PARTY_NOTICES.md)
