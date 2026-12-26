#!/usr/bin/env python3
"""Build an offline, randomized side-by-side quality review of two benchmark runs."""

import argparse
import hashlib
import json
import secrets
import shutil
from pathlib import Path

if __package__:
    from .benchmark import summarize
else:
    from benchmark import summarize


def load_run(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["version"] != 1 or not report["samples"]:
        raise ValueError(f"{folder}: empty or unsupported report")
    if any("error" in r for r in report["warmup"] + report["samples"]):
        raise ValueError(
            f"{folder}: one or more failed requests. Inspect report.json and rerun."
        )
    images = {}
    groups = {}
    profiles = set()
    for row in report["samples"]:
        req, actual = row["request"], row["actual"]
        size = f"{req['width']}x{req['height']}"
        key = (req["prompt"], req["seed"], size)
        if key in images or str(req["seed"]) != actual.get("Seed"):
            raise ValueError(f"{folder}: duplicate pair or unconfirmed seed")
        if size != actual.get("Native-Size"):
            raise ValueError(f"{folder}: upscaled output or missing X-Native-Size")
        path = folder / row["file"]
        if (
            path.parent != folder
            or path.is_symlink()
            or path.suffix != ".png"
            or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"{folder}: invalid or changed PNG")
        images[key] = path
        groups.setdefault(size, []).append(row)
        profiles.add(
            tuple(
                (k, actual.get(k))
                for k in (
                    "Device",
                    "Model",
                    "Model-Id",
                    "Steps",
                    "Precision",
                    "Compile",
                    "Attention",
                    "Adapter",
                    "VAE",
                )
            )
        )
    if len(profiles) != 1:
        raise ValueError(f"{folder}: runtime configuration changed mid-run")
    details = {
        "summary": {k: summarize(v) for k, v in groups.items()},
        "profile": dict(profiles.pop()),
        "warmup": len(report["warmup"]),
        "started": report["started"],
        "suite": report["suite"],
    }
    return images, details


def compare(baseline, candidate, out):
    if baseline.resolve() == candidate.resolve():
        raise ValueError("Provide two distinct run directories")
    a, reference = load_run(baseline)
    b, contender = load_run(candidate)
    if a.keys() != b.keys():
        raise ValueError("Prompt, seed and size must match for every pair")
    out.mkdir(parents=True, exist_ok=False)
    image_dir = out / "pairs"
    image_dir.mkdir()
    keys = list(a)
    rng = secrets.SystemRandom()
    rng.shuffle(keys)
    pairs = []
    for i, key in enumerate(keys):
        prompt, seed, size = key
        side = rng.randrange(2)
        inputs = (b[key], a[key]) if side == 0 else (a[key], b[key])
        for j, path in enumerate(inputs):
            shutil.copyfile(path, image_dir / f"{i}-{j}.png")
        pairs.append({"prompt": prompt, "seed": seed, "size": size, "candidate": side})
    data = json.dumps(
        {"pairs": pairs, "baseline": reference, "candidate": contender},
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    target = out / "index.html"
    target.write_text(template.replace("__REPORT__", data), encoding="utf-8")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/review"))
    args = parser.parse_args(argv)
    try:
        print("Open locally:", compare(args.baseline, args.candidate, args.out))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
