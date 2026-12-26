# Third-party notices

The optional 2× upscaler in [app/upscaler.py](app/upscaler.py) uses a standalone adaptation of the RRDBNet architecture. It replaces upstream framework helpers with local PyTorch modules and loads compatible weights separately.

- [BasicSR RRDBNet](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py) · Copyright 2018–2022 BasicSR Authors · [Apache License 2.0](docs/licenses/BasicSR.txt)
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) · Copyright (c) 2021, Xintao Wang · [BSD 3-Clause License](docs/licenses/Real-ESRGAN.txt)

[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) generated the benchmark samples. Model weights are downloaded separately. The [Base LoRA guide](docs/lora.md) uses the [Diffusers training example](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/train_dreambooth_lora_z_image.py). The optional [NitroFusion2](https://github.com/ChenDarYen/NitroFusion2) experiment requires its own weights. These upstream releases have their own terms.
