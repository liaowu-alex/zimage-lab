"""Local first. Only the serve command imports the web server."""

import argparse
import json
import os
import secrets
import sys
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

TOOLS = {
    "doctor": ("app.doctor", "Check hardware, Python packages and local weights"),
    "train": ("scripts.train_lora", "Check data or train a Base LoRA"),
    "experiment": (
        "scripts.experiment",
        "Plan or run matched speed and quality trials",
    ),
    "benchmark": ("scripts.benchmark", "Measure a running API and save the images"),
    "compare": ("scripts.compare", "Build a local blind review from two runs"),
    "stress": ("scripts.stress_test", "Check API throughput under load"),
}


@contextmanager
def overrides(args):
    values = {
        "ZIMAGE_MODEL": args.model,
        "ZIMAGE_PRECISION": args.precision,
        "ZIMAGE_LORA_PATH": args.lora,
        "ZIMAGE_LORA_SCALE": args.scale,
        "ZIMAGE_TORCH_COMPILE": args.compile,
    }
    old = {k: os.getenv(k) for k, v in values.items() if v is not None}
    try:
        for key in old:
            os.environ[key] = str(values[key])
        yield
    finally:
        for key, previous in old.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def render_once(args, model):
    from app.config import DEFAULT_NEGATIVE_PROMPT, MODEL_DEFAULTS, ModelMode, ModelName

    seed = args.seed if args.seed is not None else secrets.randbits(32)
    steps = args.steps or MODEL_DEFAULTS[model]["num_inference_steps"]
    negative = args.negative_prompt
    if negative is None and model == ModelName.ZIMAGE:
        negative = DEFAULT_NEGATIVE_PROMPT
    output = args.output or Path("runs") / f"{model.value}-{seed}.png"
    if output.suffix.lower() != ".png":
        raise ValueError("Choose a .png output file")
    record = output.with_suffix(".json")
    for path in (output, record):
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"Output already exists: {path}. Choose a new filename."
            )
    output.parent.mkdir(parents=True, exist_ok=True)

    from app.inference import InferenceEngine

    engine = InferenceEngine(ModelMode.SINGLE, model)
    engine.prepare()
    recipe = {
        "prompt": args.prompt,
        "negative_prompt": negative,
        "width": args.width,
        "height": args.height,
        "steps": steps,
        "seed": seed,
    }
    result = engine.render(model_name=model, **recipe)
    recipe.update(model=model.value, metrics=result.headers)
    if engine.options.lora_path:
        recipe["lora"] = Path(engine.options.lora_path).name
        recipe["scale"] = engine.options.lora_scale
    # Never overwrite old images, including when two processes choose the same seed.
    with output.open("xb") as png:
        png.write(result.data)
    with record.open("x", encoding="utf-8") as stream:
        json.dump(recipe, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Saved {output} and {record} (seed {seed}, {steps} steps)")


def run_model(command, argv):
    from app.config import DIMENSION_MULTIPLE, ModelName, get_config

    p = argparse.ArgumentParser(prog=f"zimage {command}")
    p.add_argument("--model", choices=[m.value for m in ModelName])
    p.add_argument("--precision", choices=("bf16", "auto", "fp8", "fp8-dynamic"))
    p.add_argument("--lora", help="Local .safetensors adapter")
    p.add_argument("--scale", type=float, help="LoRA strength in (0, 2]")
    p.add_argument(
        "--compile",
        nargs="?",
        const="default",
        choices=("off", "default", "reduce-overhead", "max-autotune"),
    )
    if command == "serve":
        p.add_argument("--host")
        p.add_argument("--port", type=int)
    else:
        p.add_argument("--prompt", required=True)
        p.add_argument("--negative-prompt")
        p.add_argument("--width", type=int, default=1024)
        p.add_argument("--height", type=int, default=1024)
        p.add_argument("--steps", type=int)
        p.add_argument("--seed", type=int)
        p.add_argument(
            "--output",
            type=Path,
            help="New PNG file. A matching JSON file records the prompt and parameters.",
        )
    args = p.parse_args(argv)
    with overrides(args):
        model = ModelName(os.getenv("ZIMAGE_MODEL", "zimage-turbo").lower())
        if args.scale is not None and not os.getenv("ZIMAGE_LORA_PATH", "").strip():
            p.error("--scale requires a LoRA adapter")
        if command == "serve":
            import uvicorn

            config = get_config()
            port = config["port"] if args.port is None else args.port
            if not 1 <= port <= 65535:
                p.error("port must be between 1 and 65535")
            uvicorn.run(
                "app.main:app", host=args.host or config["host"], port=port, workers=1
            )
            return
        if (
            not args.prompt.strip()
            or len(args.prompt) > 8192
            or len(args.negative_prompt or "") > 8192
        ):
            p.error("provide a non-empty prompt, max 8192 characters per prompt")
        if any(
            not 64 <= v <= 2048 or v % DIMENSION_MULTIPLE
            for v in (args.width, args.height)
        ):
            p.error("width and height must be multiples of 16 in [64, 2048]")
        if args.seed is not None and not 0 <= args.seed < 2**32:
            p.error("seed must be an unsigned 32-bit integer")
        limit = 4 if model == ModelName.NITRO else 100
        if args.steps is not None and not 1 <= args.steps <= limit:
            p.error(f"steps must be in [1, {limit}]")
        render_once(args, model)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="zimage", description="Z-Image Lab")
    sub = parser.add_subparsers(dest="command", metavar="command")
    sub.add_parser(
        "generate", help="Save one PNG and its settings without starting a server"
    )
    sub.add_parser("serve", help="Start the optional single-worker HTTP API")
    for name, (_, purpose) in TOOLS.items():
        sub.add_parser(name, help=purpose)
    if not argv:
        parser.print_help()
        return 0
    command = parser.parse_args(argv[:1]).command
    try:
        if command in TOOLS:
            if command in ("train", "benchmark", "stress"):
                from app.config import model_root

                if command == "train" and not any(
                    a == "--model" or a.startswith("--model=") for a in argv
                ):
                    argv.extend(["--model", str(model_root() / "zimage")])
            module, _ = TOOLS[command]
            return import_module(module).main(argv[1:])
        return run_model(command, argv[1:])
    except ModuleNotFoundError as exc:
        extra = {
            "uvicorn": "serve",
            "fastapi": "serve",
            "peft": "lora",
            "torchao": "fp8",
            "gguf": "gguf",
            "requests": "bench",
            "httpx": "bench",
        }.get(exc.name)
        if not extra:
            raise
        parser.error(
            f"Missing {exc.name}. Install with python -m pip install -e '.[{extra}]'"
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"zimage {command}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
