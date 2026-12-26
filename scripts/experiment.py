"""Run isolated single-GPU comparisons using short-lived local Python services."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import requests

if __package__:
    from . import benchmark, compare
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import benchmark, compare

from app.config import PROJECT_ROOT, model_root

ROOT = PROJECT_ROOT
HOST = "127.0.0.1"
TURBO = "zimage-turbo"
NITRO = "nitrofusion2"
# (run, model, precision, compile mode, steps)
BASE = ("baseline", TURBO, "bf16", "0", 9)
PROFILES = {
    # Avoid reusing CUDA graph outputs across repeated denoising steps by default.
    "compiled": (TURBO, "bf16", "default", 9),
    "fp8": (TURBO, "fp8-dynamic", "default", 9),
    "six-bf16": (TURBO, "bf16", "default", 6),
    "six": (TURBO, "fp8-dynamic", "default", 6),
    "nitro": (NITRO, "bf16", "0", 2),
}


def environment(profile, port):
    _, model, precision, compile_mode, _ = profile
    return dict(
        {k: v for k, v in os.environ.items() if not k.startswith("UVICORN_")},
        ZIMAGE_MODE="single",
        ZIMAGE_MODEL=model,
        ZIMAGE_PRECISION=precision,
        ZIMAGE_ATTENTION="sdpa",
        ZIMAGE_TORCH_COMPILE=compile_mode,
        ZIMAGE_LORA_PATH="",
        ZIMAGE_GC_INTERVAL="0",
        ZIMAGE_UPSCALER="0",
        ZIMAGE_TRT_VAE="0",
        ZIMAGE_TINY_VAE="0",
        ZIMAGE_VAE_TILING="1",
        ZIMAGE_HOST=HOST,
        ZIMAGE_PORT=str(port),
        ZIMAGE_MODEL_DIR=str(model_root()),
        ZIMAGE_API_KEY=secrets.token_urlsafe(32),
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        ZIMAGE_GGUF_MODEL="",
        ZIMAGE_LORA_SCALE="1.0",
        SDCPP_DIFFUSION_MODEL="",
        SDCPP_LLM_PATH="",
        SDCPP_VAE_PATH="",
    )


def verify(folder, profile, *, styles=False):
    _, model, precision, compile_mode, steps = profile
    report = json.loads((folder / "report.json").read_text())
    expected = {
        "Precision": precision,
        "Compile": "off" if compile_mode == "0" else compile_mode,
        "Model": model,
        "Native-Size": "1024x1024",
        "Steps": str(steps),
        "VAE": "tiled",
        "Attention": "native",
        "Adapter": "nf2-dedistill" if model == NITRO else "none",
    }
    rows = report["samples"]
    if styles:
        prompts = benchmark.style_prompts()
        warmup = report["warmup"]
        if len(rows) != 10 or len(warmup) != 2 or report["suite"] is not True:
            raise ValueError("Expected exactly 10 style samples and 2 warmups")
        for i, row in enumerate(warmup + rows, start=-2):
            seed = 41 if i < 0 else 42
            request = {
                "width": 1024,
                "height": 1024,
                "model": model,
                "steps": steps,
                "prompt": prompts[i],
                "seed": seed,
            }
            echoed_seed = row.get("actual", {}).get("Seed")
            if row.get("request") != request or echoed_seed != str(seed):
                raise ValueError(f"Style request or seed mismatch at index {i}")
    elif len(rows) != 30 or not report["suite"] or len(report["warmup"]) < 2:
        raise ValueError("Expected a full suite with at least two warmup requests")
    for row in rows + report["warmup"]:
        actual = row.get("actual", {})
        if "error" in row or any(actual.get(k) != v for k, v in expected.items()):
            raise ValueError("Profile or response mismatch. Inspect report.json")
    return benchmark.summarize(rows)


@contextmanager
def child(args, env, **kwargs):
    """Reap only our own subprocess, including on Ctrl+C or a failed sibling."""
    proc = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, **kwargs)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def check_alive(server):
    code = server.poll()
    if code is not None:
        raise RuntimeError(
            f"Local server exited ({code}). Inspect the startup log above."
        )


def wait_ready(server, url, model, timeout):
    deadline = time.monotonic() + timeout
    with requests.Session() as session:
        session.trust_env = False
        while time.monotonic() < deadline:
            check_alive(server)
            try:
                res = session.get(f"{url}/health", timeout=1, allow_redirects=False)
                if res.status_code == 200:
                    state = res.json()
                    if state.get("status") == "failed":
                        raise RuntimeError(
                            "Model warmup failed. Inspect the startup log above."
                        )
                    if state.get("ready") and model in state.get("loaded_models", []):
                        return
            except requests.RequestException:
                pass
            time.sleep(0.5)
    raise TimeoutError(f"Server was not ready within {timeout}s")


def run_group(profile, out, port, ready_timeout=1800, *, styles=False):
    label, model, _, _, steps = profile
    dest = out / label
    env = environment(profile, port)
    url = f"http://{HOST}:{port}"
    # Hold the bound socket until both children exit. If the port is occupied,
    # even our first readiness probe must not reach an unrelated service.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((HOST, port))
        listener.listen()
        fd = listener.fileno()
        args = [
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            HOST,
            "--port",
            str(port),
            "--workers",
            "1",
            "--loop",
            "asyncio",
            "--fd",
            str(fd),
        ]
        with child(args, env, pass_fds=(fd,)) as server:
            wait_ready(server, url, model, ready_timeout)
            client_args = [
                str(Path(__file__).with_name("benchmark.py").resolve()),
                "--styles" if styles else "--suite",
                "--model",
                model,
                "--steps",
                str(steps),
                "--url",
                url,
                "--timeout",
                "900",
                "--out",
                str(dest),
            ]
            with child(client_args, env) as client:
                while client.poll() is None:
                    check_alive(server)
                    time.sleep(0.25)
                if client.returncode:
                    raise subprocess.CalledProcessError(client.returncode, client.args)
    return verify(dest, profile, styles=styles)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profiles", nargs="+", choices=PROFILES)
    ap.add_argument(
        "--styles",
        action="store_true",
        help="Compare 10 style prompts at seed 42 (default profiles: fp8 six)",
    )
    ap.add_argument(
        "--compile",
        choices=("default", "reduce-overhead", "max-autotune"),
        help="Compiler mode for compiled, fp8, six-bf16 and six (default: default).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs" / datetime.now(UTC).strftime("test-%Y%m%d-%H%M%S"),
    )
    ap.add_argument("--port", type=int, default=12028)
    ap.add_argument(
        "--ready-timeout", type=int, default=1800, help="Startup timeout per group (s)"
    )
    ap.add_argument(
        "--run",
        action="store_true",
        help="Start temporary local Python services. Otherwise only print the plan.",
    )
    args = ap.parse_args(argv)
    if args.styles:
        benchmark.style_prompts()  # Validate the packaged data before starting a server.
    if args.profiles is None:
        args.profiles = ["fp8", "six"] if args.styles else ["compiled"]
    if len(set(args.profiles)) != len(args.profiles) or not 1024 <= args.port <= 65535:
        ap.error("Use unique profiles and an unprivileged port")
    plan = [BASE]
    for name in args.profiles:
        model, precision, mode, steps = PROFILES[name]
        if args.compile and mode != "0":
            mode = args.compile
        plan.append((name, model, precision, mode, steps))
    for row in plan:
        print(" · ".join(map(str, row)), flush=True)
    if not args.run:
        count = (
            "10 generated images at seed 42" if args.styles else "30 generated images"
        )
        print(
            f"Preview only. Each row uses 2 warmups and {count}. Add --run on an idle GPU host."
        )
        return 0
    if os.name != "posix":
        ap.error("The experiment requires Linux with support for inherited sockets")
    if args.ready_timeout < 1:
        ap.error("Use a positive --ready-timeout")
    required = ["zimage-turbo/model_index.json"]
    if "nitro" in args.profiles:
        required += [
            "nitrofusion2/transformer/config.json",
            "nitrofusion2/nf2-dedistill-lora.safetensors",
        ]
    for name in required:
        if not (model_root() / name).is_file():
            ap.error(f"Missing {model_root() / name}. See docs/acceleration.md")
    root = args.out.resolve()
    if root.exists():
        ap.error("Choose an unused --out directory")
    root.mkdir(parents=True)
    records = {}
    for profile in plan:
        label = profile[0]
        try:
            records[label] = run_group(
                profile, root, args.port, args.ready_timeout, styles=args.styles
            )
            if label != "baseline":
                print(
                    "Review:",
                    compare.compare(
                        root / "baseline", root / label, root / ("review-" + label)
                    ),
                )
        except (
            OSError,
            ValueError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as exc:
            records[label] = {"error": str(exc)}
            print(f"{label} failed: {exc}", file=sys.stderr)
        (root / "summary.json").write_text(json.dumps(records, indent=2))
        if "error" in records["baseline"]:
            break
    print("Measurements:", root / "summary.json", "· quality pending blind review")
    return int(any("error" in r for r in records.values()))


if __name__ == "__main__":
    raise SystemExit(main())
