#!/usr/bin/env python3
"""Capture reproducible PNGs and time single-request HTTP round trips."""

import argparse
import hashlib
import io
import json
import math
import os
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import requests
from PIL import Image

# Versioned by the prompt text in each report. Change only between studies.
PROMPTS = (
    "早晨的小书店，木门上只有一块写着「山海书局」的蓝色招牌，正面摄影。",
    'A café window at dusk with the exact lettering "OPEN 7 DAYS", editorial photograph.',
    "一位老人坐在窗边用双手编竹篮，手部特写，自然光，清晰的竹条纹理。",
    "Studio portrait of a violinist with curly hair and freckles, soft side light, plain wall.",
    "一只红色陶壶，左边两颗柠檬，右边一个透明水杯，俯拍白桌面。",
    "Macro product photo of a mechanical watch, polished steel, thin engraved lines, black velvet.",
    "蓝色水彩小说封面插画，白发少年在窗边写信，右上角留白，不要文字。",
    "Snowy mountains at sunrise, a lone green tent far below, fine pine branches in the foreground.",
    "雨后的夜市，白色雨伞下两人相视而笑，远处自行车和灯光倒影，纪实摄影。",
    "Minimalist architectural interior, sunlit curved stairs, smooth gradients and straight railings.",
)
HEADERS = (
    "Seed",
    "Model",
    "Steps",
    "Native-Size",
    "Precision",
    "Compile",
    "Attention",
    "Adapter",
    "Model-Id",
    "Device",
    "Pipeline-Ms",
    "Engine-Ms",
    "Queue-Ms",
    "VAE",
    "Peak-VRAM-MiB",
)


def style_prompts():
    path = Path(__file__).with_name("style_prompts.json")
    prompts = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(prompts, list)
        or not all(isinstance(p, str) and p.strip() for p in prompts)
        or len(prompts) != 10
        or len(set(prompts)) != 10
    ):
        raise ValueError("Expected ten distinct style prompts")
    return prompts


def resolution(value):
    try:
        w, h = map(int, value.lower().split("x"))
        if all(64 <= n <= 2048 and n % 16 == 0 for n in (w, h)):
            return w, h
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use WxH, both 64..2048 in multiples of 16")


def summarize(rows):
    times = sorted(row["seconds"] for row in rows if "error" not in row)
    failed = len(rows) - len(times)
    stats = {
        "attempts": len(rows),
        "runs": len(times),
        "failed": failed,
        "failure_rate": failed / len(rows),
        "within_2s": sum(t <= 2 for t in times),
    }
    if times:
        stats.update(
            mean=statistics.mean(times),
            median=statistics.median(times),
            p50=statistics.median(times),
            p95=times[math.ceil(len(times) * 0.95) - 1],
            min=times[0],
            max=times[-1],
            stdev=statistics.stdev(times) if len(times) > 1 else 0,
        )
    peak = [
        float(r["actual"]["Peak-VRAM-MiB"])
        for r in rows
        if r.get("actual", {}).get("Peak-VRAM-MiB") is not None
    ]
    if peak:
        stats["peak_allocated_mib"] = max(peak)
    return stats


def measure(session, url, payload, path, timeout):
    """Time until the final response byte. Validate and save the image after timing."""
    row = {"request": payload}
    start = time.perf_counter()
    try:
        resp = session.post(url, json=payload, timeout=timeout, allow_redirects=False)
        data = resp.content
    except requests.RequestException as exc:
        return dict(row, error=type(exc).__name__, seconds=time.perf_counter() - start)
    row["seconds"] = time.perf_counter() - start
    if resp.status_code != 200:
        return dict(row, error=f"HTTP {resp.status_code}")
    row["actual"] = actual = {key: resp.headers.get(f"X-{key}") for key in HEADERS}
    for field in ("seed", "model", "steps"):
        echoed = actual[field.title()]
        if field in payload and echoed is not None and echoed != str(payload[field]):
            return dict(row, error=f"X-{field.title()} mismatch")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format != "PNG" or img.size != (payload["width"], payload["height"]):
                return dict(row, error="Unexpected image format or size")
            img.load()
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return dict(row, error="Invalid image")
    if path:
        path.write_bytes(data)
        row.update(file=path.name, sha256=hashlib.sha256(data).hexdigest())
    return row


def wait_ready(base, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = requests.get(f"{base}/health", timeout=3, allow_redirects=False)
            if resp.status_code == 200:
                state = resp.json()
                if state.get("status") == "failed":
                    raise SystemExit("Server warmup failed. Check the service logs.")
                if state.get("loaded_models"):
                    return
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1)
    raise SystemExit("Server not ready. Check /health or increase --ready-timeout.")


def benchmark(session, args):
    if args.styles:
        prompts = style_prompts()
    else:
        prompts = PROMPTS if args.suite else [args.prompt]
    report = {
        "version": 1,
        "started": datetime.now(UTC).isoformat(),
        "suite": args.suite,
        "warmup": [],
        "samples": [],
        "summary": {},
    }
    for width, height in args.resolutions:
        size = f"{width}x{height}"
        payload = {"width": width, "height": height, "model": args.model}
        if args.steps is not None:
            payload["steps"] = args.steps
        rows = []
        count = args.runs * len(prompts)
        for i in range(-args.warmup, count):
            task = dict(
                payload,
                prompt=prompts[i % len(prompts)],
                seed=(args.seed + i // len(prompts)) % (2**32),
            )
            path = None if i < 0 else args.out / f"{size}-{i:04}.png"
            row = measure(session, f"{args.url}/generate", task, path, args.timeout)
            if i < 0:
                report["warmup"].append(row)
            else:
                rows.append(row)
            print(
                size,
                "warmup" if i < 0 else f"{i + 1}/{count}",
                row.get("error", f"{row['seconds']:.3f}s"),
                flush=True,
            )
        report["samples"].extend(rows)
        report["summary"][size] = summarize(rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:2028")
    parser.add_argument("--model", default="zimage-turbo")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--prompt", default="A golden dragon on a mountain peak, fantasy art"
    )
    modes.add_argument(
        "--suite", action="store_true", help="Run 10 bilingual cases per seed"
    )
    modes.add_argument(
        "--styles", action="store_true", help="Run the 10 style prompts once at seed 42"
    )
    parser.add_argument("--steps", type=int, help="Forwarded as num_inference_steps")
    parser.add_argument(
        "--seed", type=int, default=42, help="First seed, increases per round"
    )
    parser.add_argument(
        "--runs", type=int, help="Seeds per prompt and resolution (default 3, styles 1)"
    )
    parser.add_argument(
        "--warmup", type=int, default=2, help="Extra requests per resolution"
    )
    parser.add_argument(
        "--resolutions", nargs="+", type=resolution, help="e.g. 1024x1024 1280x720"
    )
    parser.add_argument(
        "--ready-timeout", type=int, default=900, help="Health check timeout (s)"
    )
    parser.add_argument(
        "--timeout", type=int, default=300, help="HTTP connect and read timeout (s)"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    )
    args = parser.parse_args(argv)
    args.url = args.url.rstrip("/")
    if args.runs is None:
        args.runs = 1 if args.styles else 3
    if args.styles:
        schedule = (args.runs, args.seed, args.warmup)
        if schedule != (1, 42, 2) or args.resolutions not in (None, [(1024, 1024)]):
            parser.error("--styles requires 1 run, seed 42, 2 warmups and 1024x1024")
        args.suite = True
    if args.steps is not None and not 1 <= args.steps <= 100:
        parser.error("steps must be in 1..100")
    if not 0 <= args.seed < 2**32 or not 1 <= args.runs <= 2**32:
        parser.error("use an unsigned 32-bit seed and a positive run count")
    if args.warmup < 0 or min(args.timeout, args.ready_timeout) <= 0:
        parser.error("warmup must be nonnegative and timeouts must be positive")
    if not args.resolutions:
        args.resolutions = [(1024, 1024)]
        if not args.suite:
            args.resolutions.extend([(1280, 720), (1728, 1152)])
    if len(set(args.resolutions)) < len(args.resolutions):
        parser.error("duplicate resolution")
    if args.out.exists():
        parser.error("output exists, choose a fresh --out directory")
    wait_ready(args.url, args.ready_timeout)
    args.out.mkdir(parents=True)
    with requests.Session() as session:
        if key := os.environ.get("ZIMAGE_API_KEY", "").strip():
            session.headers["X-API-Key"] = key
        report = benchmark(session, args)
    target = args.out / "report.json"
    target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved {target}. Latency alone cannot establish image quality.")
    return int(any("error" in r for r in report["samples"] + report["warmup"]))


if __name__ == "__main__":
    raise SystemExit(main())
