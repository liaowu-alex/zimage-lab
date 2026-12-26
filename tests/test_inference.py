"""No pretrained weights. Run real Diffusers modules at a tiny size on CPU."""

import io

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.config import MODEL_REPO_MAP, ModelMode, ModelName
from app.main import create_app
from app.options import Settings


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    import os

    for key in list(os.environ):
        if key.startswith(("SDCPP_", "ZIMAGE_")) and key != "ZIMAGE_TEST_TRAINER":
            monkeypatch.delenv(key)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.mark.parametrize(
    "key,value",
    [
        ("ZIMAGE_GC_INTERVAL", "-1"),
        ("ZIMAGE_LORA_SCALE", "nan"),
        ("ZIMAGE_TORCH_COMPILE", "unknown"),
        ("ZIMAGE_PRECISION", "fp8"),
        ("ZIMAGE_LORA_PATH", "absent.safetensors"),
        ("ZIMAGE_ATTENTION", "skip"),
    ],
)
def test_invalid_options(key, value, monkeypatch):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        Settings.read(ModelMode.SINGLE, ModelName.ZIMAGE_TURBO)


def test_fp8_never_overrides_base_or_style(tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    path.touch()
    monkeypatch.setenv("ZIMAGE_FP8_MODEL", str(path))
    assert Settings.read(ModelMode.SINGLE, ModelName.ZIMAGE_TURBO).precision == "fp8"
    assert Settings.read(ModelMode.SINGLE, ModelName.ZIMAGE).precision == "bf16"
    monkeypatch.setenv("ZIMAGE_LORA_PATH", str(path))
    assert Settings.read(ModelMode.SINGLE, ModelName.ZIMAGE_TURBO).precision == "bf16"
    with pytest.raises(ValueError):
        Settings.read(ModelMode.DUAL, ModelName.ZIMAGE)


@pytest.mark.parametrize(
    "payload",
    [
        {"seed": -1},
        {"seed": 2**32},
        {"seed": True},
        {"seed": 1.5},
        {"prompt": " "},
        {"width": 65},
        {"lora_path": "invalid"},
    ],
)
@pytest.mark.asyncio
async def test_reproducibility_contract(payload):
    app = create_app(disable_lifespan=True)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post("/generate", json={"prompt": "test", **payload})
        assert resp.status_code == 400
        assert (await client.get("/ready")).status_code == 503


def test_real_rope_masked_parity(tiny_zimage):
    import torch

    from app.accelerate import enable_real_rope

    tr = tiny_zimage.transformer
    x = torch.randn(2, 5, 32)
    pos = torch.arange(15).view(5, 3)
    mask = torch.tensor([[True] * 5, [True, True, False, False, False]])
    attn = tr.layers[0].attention
    original = type(attn.processor).__call__

    def score():
        freqs = (
            tr.rope_embedder(pos)
            .unsqueeze(0)
            .expand(2, -1, *tr.rope_embedder(pos).shape[1:])
        )
        return attn(x, attention_mask=mask, freqs_cis=freqs)

    expected = score()
    enable_real_rope(tr, "cpu")
    torch.testing.assert_close(score(), expected, atol=1e-5, rtol=1e-5)
    from diffusers.models.transformers.transformer_z_image import (
        ZSingleStreamAttnProcessor,
    )

    assert original is ZSingleStreamAttnProcessor.__call__


def _cpu_engine(model):
    import torch

    from app.inference import InferenceEngine

    torch.set_num_threads(1)
    engine = InferenceEngine(ModelMode.SINGLE, model)
    engine.device = "cpu"
    engine.dtype = torch.float32
    engine.load_model(model)
    engine.is_ready = True
    return engine


@pytest.mark.asyncio
async def test_tiny_pipeline_through_api(tmp_path, monkeypatch, tiny_zimage):
    model = ModelName.ZIMAGE
    tiny_zimage.save_pretrained(tmp_path / "base")
    monkeypatch.setitem(MODEL_REPO_MAP, model, str(tmp_path / "base"))
    monkeypatch.setenv("ZIMAGE_MODEL", model.value)
    app = create_app(disable_lifespan=True)
    app.state.engine = _cpu_engine(model)
    app.state.status = "ok"
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get("/ready")).status_code == 200

        async def render(seed):
            r = await client.post(
                "/generate",
                json={
                    "prompt": "a",
                    "seed": seed,
                    "steps": 2,
                    "width": 64,
                    "height": 64,
                },
            )
            assert r.status_code == 200, r.text[:100]
            assert r.headers["X-Seed"] == str(seed)
            assert r.headers["X-Native-Size"] == "64x64"
            assert r.headers["X-Model"] == "zimage"
            assert r.headers["X-Adapter"] == "none"
            assert (
                float(r.headers["X-Engine-Ms"]) >= float(r.headers["X-Pipeline-Ms"]) > 0
            )
            assert Image.open(io.BytesIO(r.content)).size == (64, 64)
            return r.content

        assert await render(0) == await render(0) != await render(1)
        resp = await client.post(
            "/generate", json={"model": "nitrofusion2", "prompt": "a"}
        )
        assert resp.status_code == 400


def test_two_step_path_with_real_adapter(tmp_path, monkeypatch, tiny_zimage):
    import torch
    from peft import LoraConfig, get_peft_model_state_dict
    from safetensors.torch import save_file

    from app.nitro import ADAPTER

    root = tmp_path / "nf"
    tiny_zimage.save_pretrained(tmp_path / "turbo")
    tiny_zimage.transformer.save_pretrained(root / "transformer")
    tiny_zimage.transformer.add_adapter(
        LoraConfig(
            r=2, lora_alpha=2, target_modules=["to_q", "to_k"], init_lora_weights=False
        )
    )
    weights = {
        "transformer." + k: v
        for k, v in get_peft_model_state_dict(tiny_zimage.transformer).items()
    }
    save_file(weights, root / ADAPTER)
    monkeypatch.setitem(MODEL_REPO_MAP, ModelName.ZIMAGE_TURBO, str(tmp_path / "turbo"))
    monkeypatch.setitem(MODEL_REPO_MAP, ModelName.NITRO, str(root))
    engine = _cpu_engine(ModelName.NITRO)
    pipe = engine.pipelines[ModelName.NITRO]
    calls = []
    old = pipe.set_adapters

    def record(name, scale):
        calls.append(scale)
        return old(name, scale)

    monkeypatch.setattr(pipe, "set_adapters", record)
    with torch.no_grad():
        first = engine.render("a", ModelName.NITRO, width=64, height=64, seed=7)
        second = engine.render("a", ModelName.NITRO, width=64, height=64, seed=7)
    assert calls == [0.5, 0, 0.5, 0]
    assert first.data == second.data
    assert first.headers["X-Steps"] == "2"


def test_fp8_target_selection_and_file_check(tiny_zimage, tmp_path):
    import torch
    from safetensors.torch import save_file

    from app.accelerate import _load_fp8_file, fp8_linear

    model = tiny_zimage.transformer
    selected = {
        name for name, layer in model.named_modules() if fp8_linear(layer, name)
    }
    assert "layers.0.attention.to_q" in selected
    assert all("embedder" not in name and "modulation" not in name for name in selected)
    assert not fp8_linear(torch.nn.Linear(31, 32), "layers.1.attention.to_k")
    # Float8 storage can be checked entirely on CPU, without running a CUDA kernel.
    path = tmp_path / "raw.safetensors"
    raw = {
        "model.diffusion_model." + key: value.to(torch.float8_e4m3fn)
        for key, value in model.state_dict().items()
    }
    save_file(raw, path)
    _load_fp8_file(model, str(path))
    raw["weight_scale"] = torch.ones(1)
    save_file(raw, path)
    with pytest.raises(ValueError, match="scaled FP8"):
        _load_fp8_file(model, str(path))


def test_full_tiny_block_compiled_parity(tiny_zimage):
    import torch

    from app.accelerate import enable_real_rope

    tr = tiny_zimage.transformer

    def draw():
        return tiny_zimage(
            prompt="a",
            height=32,
            width=32,
            max_sequence_length=16,
            generator=torch.Generator().manual_seed(19),
            num_inference_steps=2,
            guidance_scale=0,
            output_type="latent",
        ).images

    orig = draw()
    enable_real_rope(tr, "cpu")
    # Exercise Dynamo graph capture on CPU. This does not test CUDA Inductor performance.
    tr.compile_repeated_blocks(backend="eager")
    torch.testing.assert_close(draw(), orig, atol=1e-5, rtol=1e-5)


@pytest.mark.asyncio
async def test_boot_failure_is_reported(monkeypatch):
    import asyncio

    def fail(state):
        raise RuntimeError("test-only warmup failure")

    monkeypatch.setattr("app.main._initialize", fail)
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        for _ in range(100):
            if app.state.status != "starting":
                break
            await asyncio.sleep(0.01)
        state = (await client.get("/health")).json()
        assert state["status"] == "failed" and not state["ready"]
        assert (await client.get("/ready")).status_code == 503
        assert (
            await client.post("/generate", json={"prompt": "hello"})
        ).status_code == 503
    assert app.state.status == "stopped"


@pytest.mark.asyncio
async def test_queue_and_recovery_during_real_lifespan(monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace

    events = []
    unblock = threading.Event()

    def render(*args):
        events.append(threading.get_ident())
        assert unblock.wait(5)
        if args[0] == "fail":
            raise RuntimeError("deliberate")
        return SimpleNamespace(data=b"test", headers={})

    def warm(state):
        events.append(threading.get_ident())
        state.engine = SimpleNamespace(
            is_ready=True,
            mode=ModelMode.SINGLE,
            default_model=ModelName.ZIMAGE_TURBO,
            render=render,
            pipelines={},
            collect=lambda: events.append(threading.get_ident()),
        )
        state.status = "ok"

    monkeypatch.setattr("app.main._initialize", warm)
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        for _ in range(100):
            if app.state.status == "ok":
                break
            await asyncio.sleep(0.01)
        tasks = [
            asyncio.create_task(client.post("/generate", json={"prompt": str(i)}))
            for i in range(5)
        ]
        for _ in range(100):
            if app.state.queue.semaphore.locked():
                break
            await asyncio.sleep(0.01)
        try:
            assert (
                await client.post("/generate", json={"prompt": "overflow"})
            ).status_code == 429
        finally:
            unblock.set()
        assert [r.status_code for r in await asyncio.gather(*tasks)] == [200] * 5
        assert (
            await client.post("/generate", json={"prompt": "fail"})
        ).status_code == 500
        assert (
            await client.post("/generate", json={"prompt": "again"})
        ).status_code == 200
    assert len(events) == 9 and len(set(events)) == 1
