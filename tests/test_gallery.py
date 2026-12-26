"""Verify the published gallery without contacting an image host."""

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

import pytest

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "docs/rtx5090"
STYLES = ROOT / "docs/styles"
SCENES = (
    "bookstore",
    "cafe",
    "basket-weaving",
    "violinist",
    "teapot",
    "watch",
    "watercolor",
    "mountains",
    "night-market",
    "staircase",
)
PROFILES = {
    "baseline": ("9", "bf16", "off"),
    "compiled": ("9", "bf16", "default"),
    "fp8": ("9", "fp8-dynamic", "default"),
    "six-bf16": ("6", "bf16", "default"),
    "six": ("6", "fp8-dynamic", "default"),
}


@pytest.mark.skipif(not GALLERY.exists(), reason="Gallery omitted from this checkout")
def test_gallery_originals_match_measurements():
    with (GALLERY / "measurements.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    data = {(int(r["sample_index"]), r["mode"]): r for r in rows}
    seeds = {int(r["seed"]) for r in rows}
    assert seeds == {42, 43, 44}
    assert len(data) == len(rows) == len(SCENES) * len(seeds) * len(PROFILES)
    expected = set()
    for seed in seeds:
        for offset, scene in enumerate(SCENES):
            index = (seed - 42) * len(SCENES) + offset
            for mode, profile in PROFILES.items():
                row = data[index, mode]
                image = GALLERY / scene / f"{index:02d}-{mode}.png"
                expected.add(image)
                assert row["seed"] == str(seed), image
                assert row["prompt"] == data[offset, "baseline"]["prompt"], image
                actual = row["steps"], row["precision"], row["compile_mode"]
                assert actual == profile, image
                assert image.is_file() and not image.is_symlink(), image
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                assert digest == row["png_sha256"], image
    assert set(GALLERY.rglob("*.png")) == expected
    index_page = (GALLERY / "README.md").read_text(encoding="utf-8")
    for scene in SCENES:
        assert f"]({scene}/)" in index_page
        page = (GALLERY / scene / "README.md").read_text(encoding="utf-8")
        names = re.findall(rf"/rtx5090/{scene}/([\w-]+\.png)", page)
        assert Counter(names) == Counter(
            p.name for p in expected if p.parent.name == scene
        )


def test_homepages_share_gallery_images():
    def images(page):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert "](docs/rtx5090/)" in text
        return re.findall(r"docs/rtx5090/[\w./-]+\.png", text)

    chinese = images("README.md")
    assert chinese == images("README.en.md")
    assert len(chinese) == len(set(chinese)) == 15
    assert len({Path(path).parent for path in chinese}) == 5
    for start in range(0, len(chinese), 3):
        prefix = chinese[start].removesuffix("-baseline.png")
        assert chinese[start : start + 3] == [
            f"{prefix}-{mode}.png" for mode in ("baseline", "fp8", "six")
        ]


STYLE_MODES = ("baseline", "fp8", "six")
CARD_4090D = Path("rtx-4090d")


@pytest.mark.skipif(
    not STYLES.exists(), reason="Style gallery omitted from this checkout"
)
@pytest.mark.parametrize(
    "folder,device,summary",
    [
        (STYLES, "RTX 5090", [(3.075, 0), (1.796, 6), (1.282, 6)]),
        (STYLES / CARD_4090D, "RTX 4090 D", [(5.183, 0), (2.753, 0), (1.959, 5)]),
    ],
)
def test_style_gallery_matches_prompts_and_timings(folder, device, summary):
    # Both cards must match the same six prompts, indices, seed and three profiles.
    environment = (folder / "environment.txt").read_text(encoding="utf-8")
    assert f"NVIDIA GeForce {device}" in environment.splitlines()
    prompts = json.loads(
        (ROOT / "scripts/style_prompts.json").read_text(encoding="utf-8")
    )
    with (folder / "measurements.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    data = {(int(r["sample_index"]), r["mode"]): r for r in rows}
    assert len(data) == len(rows) == 18
    expected = set()
    for mode, (p50, hits) in zip(STYLE_MODES, summary, strict=True):
        times = []
        for index in range(6):
            row = data[index, mode]
            image = folder / f"{index:02d}-{mode}.png"
            expected.add(image)
            assert row["seed"] == "42" and row["prompt"] == prompts[index], image
            actual = row["steps"], row["precision"], row["compile_mode"]
            assert actual == PROFILES[mode], image
            seconds = float(row["http_seconds"])
            assert math.isfinite(seconds) and seconds > 0, image
            assert int(row["within_2s"]) == int(seconds <= 2), image
            times.append(seconds)
            assert image.is_file() and not image.is_symlink(), image
            payload = image.read_bytes()
            assert payload.startswith(b"\x89PNG\r\n\x1a\n"), image
            assert payload[16:24] == (1024).to_bytes(4, "big") * 2, image
            assert hashlib.sha256(payload).hexdigest() == row["png_sha256"], image
        assert round(median(times), 3) == p50, mode
        assert sum(t <= 2 for t in times) == hits, mode
    assert set(folder.glob("*.png")) == expected


def test_style_gallery_and_homepage_pairs():
    def image_rows(page):
        rows = []
        for line in page.read_text(encoding="utf-8").splitlines():
            urls = re.findall(r"""(?:\bsrc=["']|!\[[^\]]*\]\()([^"')\s]+\.png)""", line)
            images = [
                Path(url.split("docs/styles/")[-1])
                for url in urls
                if page.parent == STYLES or "docs/styles/" in url
            ]
            if images:
                rows.append(images)
        return rows

    if STYLES.exists():
        gallery = image_rows(STYLES / "README.md")
        assert len(gallery) == 12
        for index in range(6):
            names = [Path(f"{index:02d}-{m}.png") for m in STYLE_MODES]
            pair = gallery[2 * index : 2 * index + 2]
            assert names in pair
            assert [CARD_4090D / name for name in names] in pair

    featured = image_rows(ROOT / "README.md")
    assert featured == image_rows(ROOT / "README.en.md")
    assert len(featured) == 3
    assert len({right for left, right in featured}) == 3
    for left, right in featured:
        assert re.fullmatch(r"0[0-5]-(baseline|fp8|six)\.png", str(right))
        assert left == CARD_4090D / right
