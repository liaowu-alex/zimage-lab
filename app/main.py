"""One GPU worker per process. GET /health for liveness and /ready for readiness."""

import asyncio
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import (
    DIMENSION_MULTIPLE,
    MAX_QUEUE_SIZE,
    MODEL_DEFAULTS,
    ModelMode,
    ModelName,
    get_config,
)
from app.queue import RequestQueue
from app.sd_cpp_engine import SdCppEngine

_bearer = HTTPBearer(auto_error=False)
_key = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    key: Annotated[str | None, Depends(_key)],
):
    expected = request.app.state.settings.get("api_key", "")
    if expected:
        provided = bearer.credentials if bearer else key or ""
        if not secrets.compare_digest(provided.encode(), expected.encode()):
            raise HTTPException(
                401,
                "Invalid or missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: ModelName | None = None
    prompt: str = Field(min_length=1, max_length=8192)
    negative_prompt: str | None = Field(default=None, max_length=8192)
    width: int = Field(default=1024, ge=64, le=2048, multiple_of=DIMENSION_MULTIPLE)
    height: int = Field(default=1024, ge=64, le=2048, multiple_of=DIMENSION_MULTIPLE)
    steps: int | None = Field(default=None, ge=1, le=100)
    seed: int = Field(
        default_factory=lambda: secrets.randbits(32), strict=True, ge=0, le=2**32 - 1
    )

    @field_validator("prompt")
    @classmethod
    def prompt_not_empty(cls, v):
        if not v.strip():
            raise ValueError("A non-blank prompt is required")
        return v


def _initialize(state):
    import torch

    from app.inference import InferenceEngine

    cfg = state.settings
    mode = cfg["mode"]
    if (
        mode == ModelMode.DUAL
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory < 40 * 2**30
    ):
        logger.warning(
            "Insufficient VRAM for dual mode. Using the configured single model"
        )
        mode = ModelMode.SINGLE
    engine = InferenceEngine(mode=mode, default_model=cfg["default_model"])
    engine.warmup()
    paths = [cfg["sdcpp_diffusion_model"], cfg["sdcpp_llm_path"], cfg["sdcpp_vae_path"]]
    if all(paths):
        try:
            cpp = SdCppEngine(*paths)
            cpp.warmup()
            state.cpp = cpp
        except Exception:  # noqa: BLE001 - keep the main API usable on optional plugin failure
            logger.exception("Optional /generate-gguf backend unavailable")
    state.engine = engine
    state.status = "ok"


def _close(state):
    if state.cpp:
        state.cpp.unload()
    if state.engine:
        state.engine.pipelines.clear()
        state.engine.collect()
    state.status = "stopped"


def create_app(disable_lifespan=False, settings=None):
    @asynccontextmanager
    async def lifespan(app):
        if disable_lifespan:
            yield
            return
        state = app.state
        state.engine = state.cpp = None
        state.status = "starting"
        state.queue = RequestQueue(MAX_QUEUE_SIZE)
        state.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gpu-infer"
        )
        loop = asyncio.get_running_loop()

        async def start():
            try:
                await loop.run_in_executor(state.executor, _initialize, state)
            except Exception:  # noqa: BLE001 - startup failures must reach the readiness endpoint
                state.status = "failed"
                logger.exception(
                    "Warmup failed. Check the configured model and engine options"
                )

        startup = asyncio.create_task(start())
        try:
            yield
        finally:
            await startup
            try:
                await loop.run_in_executor(state.executor, _close, state)
            finally:
                state.executor.shutdown(wait=True, cancel_futures=True)

    app = FastAPI(title="Z-Image Lab", version="1.6.0", lifespan=lifespan)
    state = app.state
    state.engine = state.cpp = state.executor = None
    state.settings = settings if settings is not None else get_config()
    state.status = "starting"
    state.queue = RequestQueue(MAX_QUEUE_SIZE)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(
            {"error": exc.detail}, status_code=exc.status_code, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        message = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
        )
        return JSONResponse({"error": message}, status_code=400)

    @app.get("/health")
    async def health():
        ready = (
            state.status == "ok" and state.engine is not None and state.engine.is_ready
        )
        return {
            "status": state.status,
            "ready": ready,
            "model": state.settings["default_model"].value,
            "loaded_models": state.engine.get_loaded_models() if ready else [],
            "sdcpp_ready": bool(state.cpp and state.cpp.is_ready),
        }

    @app.get("/ready")
    async def ready():
        data = await health()
        return JSONResponse(data, status_code=200 if data["ready"] else 503)

    async def run_job(fn):
        if not await state.queue.try_acquire():
            return JSONResponse(
                {"error": "Server busy", "queue_size": MAX_QUEUE_SIZE},
                status_code=429,
                headers={"Retry-After": "2"},
            )
        queued = time.perf_counter()
        async with _slot(state.queue), state.queue.lock:
            wait_ms = (time.perf_counter() - queued) * 1000
            future = asyncio.get_running_loop().run_in_executor(state.executor, fn)
            try:
                return await asyncio.shield(future), wait_ms
            except asyncio.CancelledError:
                # Keep the GPU slot occupied until an already running job completes.
                await asyncio.gather(future, return_exceptions=True)
                raise
            except Exception as exc:
                logger.exception("Generation failed")
                raise HTTPException(
                    500, "Generation failed. Check the service logs"
                ) from exc

    @app.post(
        "/generate", dependencies=[Depends(verify_api_key)], response_class=Response
    )
    async def generate(req: GenerateRequest):
        model = req.model or state.settings["default_model"]
        engine = state.engine
        if state.status != "ok" or not engine or not engine.is_ready:
            raise HTTPException(503, "Model is not ready. Check /health")
        if (engine.mode == ModelMode.SINGLE and model != engine.default_model) or (
            engine.mode != ModelMode.SINGLE
            and model not in (ModelName.ZIMAGE, ModelName.ZIMAGE_TURBO)
        ):
            raise HTTPException(
                400, f"Model {model.value} unavailable in this configuration"
            )
        if model == ModelName.NITRO and (req.steps or 2) > 4:
            raise HTTPException(400, "NitroFusion2 supports 1 to 4 steps")
        result = await run_job(
            partial(
                engine.render,
                req.prompt,
                model,
                req.negative_prompt,
                req.width,
                req.height,
                req.steps,
                req.seed,
            )
        )
        if isinstance(result, Response):
            return result
        img, wait_ms = result
        return Response(
            img.data,
            media_type="image/png",
            headers={**img.headers, "X-Queue-Ms": f"{wait_ms:.3f}"},
        )

    @app.post(
        "/generate-gguf",
        dependencies=[Depends(verify_api_key)],
        response_class=Response,
    )
    async def generate_gguf(req: GenerateRequest):
        if not state.cpp or not state.cpp.is_ready:
            raise HTTPException(503, "sd-cpp engine not ready")
        model = ModelName.ZIMAGE_TURBO_GGUF
        steps = req.steps or MODEL_DEFAULTS[model]["num_inference_steps"]
        result = await run_job(
            partial(
                state.cpp.generate,
                req.prompt,
                req.height,
                req.width,
                0.0,
                steps,
                req.seed,
            )
        )
        if isinstance(result, Response):
            return result
        data, wait_ms = result
        return Response(
            data,
            media_type="image/png",
            headers={
                "X-Model": model.value,
                "X-Steps": str(steps),
                "X-Seed": str(req.seed),
                "X-Native-Size": f"{req.width}x{req.height}",
                "X-Queue-Ms": f"{wait_ms:.3f}",
            },
        )

    return app


@asynccontextmanager
async def _slot(queue):
    try:
        yield
    finally:
        queue.release()


app = create_app()
