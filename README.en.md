[简体中文](README.md) · **English**

# Z-Image Lab

<picture><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="Python"></picture>
<picture><img src="https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch"></picture>
<picture><img src="https://img.shields.io/badge/RTX_5090-150_PNGs-527A14?logo=nvidia&amp;logoColor=white" alt="RTX 5090"></picture>
<picture><img src="https://img.shields.io/badge/LoRA-Z--Image_Base-7556C6" alt="LoRA"></picture>

**Z-Image Lab helps creators and developers run, tune and benchmark [Tongyi Z-Image](https://github.com/Tongyi-MAI/Z-Image) on a single NVIDIA GPU.** Generate images locally, [train a style LoRA on Z-Image Base](docs/lora.md), or serve Z-Image-Turbo through a local HTTP API. Replay the same prompts and seeds to see how a change affects latency, memory and image detail.

A cover designer may try a dozen compositions before choosing one. Saving a second per render matters, but a sheet of paper turning into an envelope can mean another round of edits. We wanted to know **whether a local application could return a usable, native 1024 × 1024 image in two seconds while keeping all nine sampling steps**.

On one RTX 5090, compilation and dynamic FP8 cut median latency from **3.044 s to 1.763 s** at nine steps. All 30 requests finished within two seconds after warm-up. In a blind AI review, the FP8 image won two of the 30 pairs and tied in usable quality in 22 more. Check critical details before using a render in production.

[Optimizations](#what-we-changed) · [Performance](#rtx-5090-benchmark) · [Sample images](#what-changes-in-the-image) · [Other GPUs](#what-to-expect-on-other-gpus) · [Run locally](#run-on-your-gpu)

## Watercolor · A letter by the window · Seed 43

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

## What to expect on other GPUs

Only the RTX 5090 has completed the full five-way test with this version. The figures below are **historical and third-party results** for the same model at 1024 × 1024. Compare timings only within the same test setup.

| GPU | Source and configuration | Reported time per image |
| --- | --- | --- |
| RTX 4090 | [Earlier v1.2.0 notes](docs/verification.md#其他显卡的记录), Turbo FP8 | About 5.8 s at 8 steps and 4.7 s at 6 steps |
| RTX 3090 24 GiB | [InsiderLLM](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/), ComfyUI, BF16, 8 steps | Median of three warm runs, 7.2 s |
| RTX 3060 12 GiB | [Same benchmark](https://insiderllm.com/guides/best-photorealism-checkpoints-local-image-generation/), BF16, 8 steps, some weights streamed from system RAM | Median of three warm runs, 19.4 s |
| RTX 5080 16 GB | [ComfyUI precision comparison and matched images](https://spareilleux.github.io/learn/comfyui/08-recent-models-quantization/), 8 steps | Two warm BF16 runs took 8.72 / 5.93 s. An INT8 network with a mixed FP8 text encoder took 3.03 / 3.05 s. |

The 3090 and 3060 tests reused the encoded prompt. In the 5080 examples, BF16 and INT8 produced similar metronomes, while NVFP4 changed the size of the metronome and objects in the background. Different memory management and timing boundaries make these runs unsuitable for predicting this project's speed or output quality.

- **Around 24 GiB**　Check [CUDA compute capability](https://developer.nvidia.com/cuda/gpus). This dynamic FP8 path requires 8.9 or higher. Try nine-step FP8 on a 4090 and BF16 on a 3090. Test a single image before starting the service. A slower card mainly changes how long you wait. If you change precision, resolution or steps to fit available memory, check image quality again.
- **16 GiB or less**　The measured FP8 request peak was 16,387 MiB, already above the 16,384 MiB available on a 16 GiB card before driver overhead and other processes. Try the 768-pixel probe below. If loading the weights fails, fewer steps will not help. Test [GGUF](docs/quantization.md#gguf) separately or use a GPU with more memory.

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

The optional [style prompts](scripts/style_prompts.json) keep a fox cycling across a bridge at seed 42 while changing the medium to cel animation, 3D, clay, cut paper, ink wash and pixel art. Four more prompts cover portraits and locations. This experiment is separate from the 150 images above.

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

The quick start skips the 202 MiB gallery. To download the originals, run `git sparse-checkout add docs/rtx5090` in the repository. Download model weights separately. The Turbo results above do not cover Base LoRA training or two-step NitroFusion2 inference.

[Changelog](CHANGELOG.md) · [Z-Image](https://github.com/Tongyi-MAI/Z-Image) · [Diffusers](https://github.com/huggingface/diffusers) · [Third-party notices](THIRD_PARTY_NOTICES.md)
