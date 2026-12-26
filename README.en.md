[简体中文](README.md) · **English**

# Z-Image Lab

<picture><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python"></picture>
<picture><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></picture>
<picture><img src="https://img.shields.io/badge/RTX_5090-150_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 5090"></picture>
<picture><img src="https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6" alt="LoRA"></picture>

Run Z-Image locally, train a style LoRA, and compare how precision, compilation and sampling steps affect the same image. Each run saves the prompt and seed so you can repeat the comparison.

**One RTX 5090, native 1024 × 1024.** With Z-Image-Turbo at nine steps, compilation and dynamic FP8 cut median warm latency from **3.044 s to 1.763 s**. At six steps it fell to **1.262 s**. Both FP8 runs returned all 30 images within two seconds.

### A letter by the window · Seed 43

> Blue watercolor novel cover. A white-haired boy writes a letter by the window. Leave the top right clear. No text.

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-baseline.png" alt="A letter by the window · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-fp8.png" alt="A letter by the window · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-six.png" alt="A letter by the window · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.052 s | 1.778 s | 1.262 s |

| BF16 · 9 steps · compiled | BF16 · 6 steps · compiled |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-compiled.png" alt="A letter by the window · BF16 · 9 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/16-six-bf16.png" alt="A letter by the window · BF16 · 6 steps · compiled" width="480"></picture> |
| 2.613 s | 1.824 s |

The prompt and seed stay fixed within each scene. The letter, bookstore sign, watch and teapot each show all five configurations. The other six scenes compare the nine-step BF16 baseline with FP8 at nine and six steps. Each time belongs to the image directly above it. Compare the two FP8 images in the first row. At six steps, the fold in the paper and the window frame change. The quick start uses the original Chinese prompt.

[150 measurements](docs/rtx5090/measurements.csv) · [90 AI reviews](docs/rtx5090/review.csv) · [Quick start](#quick-start)

## RTX 5090 benchmark

Each configuration ran the same ten English and Chinese prompts with seeds 42, 43 and 44. Once the service was ready, the client sent two warm-up requests followed by 30 timed requests, one at a time. All 150 timed requests succeeded.

| Configuration | P50 (s) | P95 (s) | Max (s) | ≤ 2 s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 · 9 steps · eager | 3.044 | 3.062 | 3.070 | 0/30 | 22,189 |
| BF16 · 9 steps · compiled | 2.608 | 2.622 | 2.624 | 0/30 | 22,189 |
| Dynamic FP8 · 9 steps · compiled | 1.763 | 1.778 | 1.779 | 30/30 | 16,387 |
| BF16 · 6 steps · compiled | 1.821 | 1.830 | 1.831 | 30/30 | 22,189 |
| Dynamic FP8 · 6 steps · compiled | 1.262 | 1.273 | 1.274 | 30/30 | 16,387 |

**Choosing a configuration**

Start with dynamic FP8 at nine steps to keep the sampling schedule and cut median latency by 42.1%. For quick composition drafts, six-step FP8 saved 58.5%. To keep BF16, try six steps with compilation. All 30 requests in that run also finished within two seconds.

**Timing**

The clock starts when the client sends the local HTTP request and stops when the complete PNG arrives. It includes inference, tiled VAE decoding, PNG encoding and local transfer. Model loading, initial compilation, warm-up, client validation and disk writes are excluded. P50 is the median. P95 is the 29th of 30 sorted times. Peak memory measures PyTorch allocations. Cold starts and concurrent users need separate tests.

**Environment**

One RTX 5090 (32 GB), driver 595.71.05, Python 3.12, PyTorch 2.11.0+cu128, TorchAO 0.17.0+cu128 and Diffusers 0.38.0. Compiled runs used `default`. Upscaling, LoRA and TensorRT were off. [Full verification notes in Chinese](docs/verification.md#rtx-5090-单卡实测)

## What changes in the image?

### Portrait of a violinist · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/03-baseline.png" alt="Portrait of a violinist · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/03-fp8.png" alt="Portrait of a violinist · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/03-six.png" alt="Portrait of a violinist · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.029 s | 1.751 s | 1.257 s |

Curls, freckles and the fingers holding the bow are clear in all three.

### Hands weaving a bamboo basket · Seed 43

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/12-baseline.png" alt="Hands weaving a bamboo basket · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/12-fp8.png" alt="Hands weaving a bamboo basket · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/12-six.png" alt="Hands weaving a bamboo basket · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.050 s | 1.764 s | 1.266 s |

The baseline shows fingers pressing a strip into the weave, while nine-step FP8 shows a loose bundle.

### Night market after the rain · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/08-baseline.png" alt="Night market after the rain · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/08-fp8.png" alt="Night market after the rain · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/08-six.png" alt="Night market after the rain · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.043 s | 1.762 s | 1.264 s |

All three show the pair smiling at each other, bicycles in the background and reflections on the wet street.

### Sunrise in the mountains · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/07-baseline.png" alt="Sunrise in the mountains · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/07-fp8.png" alt="Sunrise in the mountains · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/07-six.png" alt="Sunrise in the mountains · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.046 s | 1.764 s | 1.263 s |

The baseline shows stronger morning light on the peaks than nine-step FP8 and sharper pine needles than six-step FP8.

### Sunlit curved staircase · Seed 44

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/29-baseline.png" alt="Sunlit curved staircase · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/29-fp8.png" alt="Sunlit curved staircase · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/29-six.png" alt="Sunlit curved staircase · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.040 s | 1.760 s | 1.255 s |

The thin handrails are easier to trace in nine-step FP8 than in the baseline, but all three miss the requested straight railings.

### Café window at dusk · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/01-baseline.png" alt="Café window at dusk · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/01-fp8.png" alt="Café window at dusk · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@eb081310ff0051007cca043721fe927a2f0582f7/docs/rtx5090/01-six.png" alt="Café window at dusk · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.031 s | 1.748 s | 1.250 s |

All three spell “OPEN 7 DAYS” correctly, but nine-step FP8 adds two stray lines of text at the top right.

### Bookstore sign · Seed 42

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-baseline.png" alt="Bookstore sign · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-fp8.png" alt="Bookstore sign · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-six.png" alt="Bookstore sign · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.030 s | 1.747 s | 1.253 s |

| BF16 · 9 steps · compiled | BF16 · 6 steps · compiled |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-compiled.png" alt="Bookstore sign · BF16 · 9 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/00-six-bf16.png" alt="Bookstore sign · BF16 · 6 steps · compiled" width="480"></picture> |
| 2.596 s | 1.813 s |

All three signs in the first row correctly read 山海书局. The thin white border disappears in the six-step FP8 image.

### Mechanical watch · Seed 43

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-baseline.png" alt="Mechanical watch · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-fp8.png" alt="Mechanical watch · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-six.png" alt="Mechanical watch · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.039 s | 1.761 s | 1.255 s |

| BF16 · 9 steps · compiled | BF16 · 6 steps · compiled |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-compiled.png" alt="Mechanical watch · BF16 · 9 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/15-six-bf16.png" alt="Mechanical watch · BF16 · 6 steps · compiled" width="480"></picture> |
| 2.604 s | 1.816 s |

Look at the lettering on the dial. The letters are easier to distinguish in the baseline, while strokes merge in both FP8 images. For product shots, check small type and minute marks against the nine-step BF16 reference.

### Teapot and lemons · Seed 43

> Overhead view of a red ceramic teapot on a white table, two lemons to its left and a clear glass of water to its right.

| BF16 · 9 steps · eager | FP8 · 9 steps · compiled | FP8 · 6 steps · compiled |
| :---: | :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-baseline.png" alt="Teapot and lemons · BF16 · 9 steps · eager" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-fp8.png" alt="Teapot and lemons · FP8 · 9 steps · compiled" width="320"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-six.png" alt="Teapot and lemons · FP8 · 6 steps · compiled" width="320"></picture> |
| 3.039 s | 1.762 s | 1.256 s |

| BF16 · 9 steps · compiled | BF16 · 6 steps · compiled |
| :---: | :---: |
| <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-compiled.png" alt="Teapot and lemons · BF16 · 9 steps · compiled" width="480"></picture> | <picture><img src="https://cdn.jsdelivr.net/gh/liaowu-alex/zimage-lab@fccc1b4a5cdd21d660e670f263a420cedc391715/docs/rtx5090/14-six-bf16.png" alt="Teapot and lemons · BF16 · 6 steps · compiled" width="480"></picture> |
| 2.608 s | 1.818 s |

All five images show an extra lemon. Changing precision or step count alone may leave a counting error intact.

### Blind pair review

Each of the three configurations that met the latency target was paired with the nine-step BF16 baseline. An AI reviewer saw only the prompt and the two original images in randomized left/right order. Each pair received one vote before the settings were revealed.

| Compared with eager BF16 at 9 steps | Candidate wins | Usable tie | Baseline wins | Both unusable |
| --- | ---: | ---: | ---: | ---: |
| FP8 · 9 steps | 2 | 22 | 3 | 3 |
| BF16 · 6 steps | 0 | 23 | 2 | 5 |
| FP8 · 6 steps | 2 | 19 | 4 | 5 |

These are **preliminary AI judgments**. Human review is still pending. Criteria can drift between sets, so the vote totals should not be used to rank configurations. None passed the [strict quality checks](docs/benchmark.md#5-如实报告结论).

## Quick start

Use Linux, Python 3.11 or 3.12 and an NVIDIA GPU with native BF16 support. This example uses the CUDA 12.8 build of PyTorch and the exact prompt from the watercolor comparison. If you already have the [Turbo weights](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), set `ZIMAGE_MODEL_DIR` to the parent of `zimage-turbo` and skip the download.

```bash
git clone https://github.com/liaowu-alex/zimage-lab.git
cd zimage-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
hf download Tongyi-MAI/Z-Image-Turbo --local-dir models/zimage-turbo
python -m zimage doctor
python -m zimage generate --width 1024 --height 1024 --steps 9 --seed 43 \
  --output runs/cover.png \
  --prompt '蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。'
```

Open `runs/cover.png` for the image and `runs/cover.json` for the settings. This command loads the model, renders once and exits. Use a fresh filename for each run. For warm latency, run the experiment below.

## Reproduce all five configurations

Use the same virtual environment on an idle Linux GPU host. The runner adds the nine-step BF16 baseline automatically and starts a fresh local service for each configuration. Omit `--run` to preview the plan.

```bash
python -m pip install 'torchao==0.17.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[serve,bench,fp8]'
python -m zimage doctor --serve
OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 TOKENIZERS_PARALLELISM=false \
  python -m zimage experiment --profiles compiled fp8 six six-bf16 \
  --compile default --run --ready-timeout 950 --out runs/5090
```

Read `runs/5090/summary.json` for timings. Open `runs/5090/review-fp8/index.html` in a browser to pick images before revealing the FP8 side. Choose a new output directory for each run. In an earlier trial, `reduce-overhead` failed when a later CUDA Graphs run overwrote an output tensor. The table reports the repeat trial on a single host with `default` compilation.

### Compare six art styles in one scene

The first six [prompts](scripts/style_prompts.json) keep the scene and seed (`42`) fixed. A fox in a yellow raincoat cycles across a bridge in cel animation, 3D, clay, cut paper, ink wash and pixel art. Four more prompts cover a potter, a train passenger, a canyon and a greenhouse reading room.

```bash
python -m zimage experiment --styles --run --out runs/styles
```

The default run compares nine-step BF16 with nine- and six-step dynamic FP8. Each configuration gets two warmups and ten timed 1024 × 1024 images. Open `runs/styles/review-fp8/index.html` or `runs/styles/review-six/index.html` to compare a candidate with the baseline side by side. Omit `--run` to preview the plan.

### Serve nine-step FP8

After the experiment exits, run the following command with the same dependencies. Wait for warm-up, then send requests with `"steps": 9` to `http://127.0.0.1:2028/generate`. [Example request](使用文档.md#调用-api)

```bash
ZIMAGE_ATTENTION=sdpa ZIMAGE_VAE_TILING=1 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 \
  python -m zimage serve --model zimage-turbo --precision fp8-dynamic --compile default
```

## Guides

| Task | Detailed guides in Chinese |
| --- | --- |
| Deployment | [Local models and generation](docs/deploy.md) · [HTTP API](使用文档.md) |
| Quantization | [BF16, dynamic FP8, pre-quantized FP8 and GGUF](docs/quantization.md) |
| Fine-tuning | [Train a Z-Image Base style LoRA on your illustrations](docs/lora.md) |
| Acceleration | [Compare compilation, precision, fewer steps and two-step distillation](docs/acceleration.md) |
| Evaluation | [Review matched images and report latency and failures](docs/benchmark.md) |

The repository includes benchmark prompts and selected original images. Download model weights separately. The Turbo results above do not cover Base LoRA training or two-step NitroFusion2 inference.

[Changelog](CHANGELOG.md) · [Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [Third-party notices](THIRD_PARTY_NOTICES.md)
