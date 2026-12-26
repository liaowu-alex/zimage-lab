"""Verify the published gallery without contacting an image host."""

import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "docs/rtx5090"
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
