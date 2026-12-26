"""Exercise the benchmark and review pipeline without a GPU or network."""

import hashlib
import io
import json
from types import SimpleNamespace

import pytest
import requests
from PIL import Image

from scripts import benchmark
from scripts.compare import compare


def fake_png(payload):
    buf = io.BytesIO()
    Image.new(
        "RGB", (payload["width"], payload["height"]), (payload.get("steps", 1), 0, 0)
    ).save(buf, "PNG")
    actual = {
        f"X-{k.title()}": str(payload[k])
        for k in ("seed", "model", "steps")
        if k in payload
    }
    actual["X-Native-Size"] = f"{payload['width']}x{payload['height']}"
    return SimpleNamespace(status_code=200, content=buf.getvalue(), headers=actual)


@pytest.fixture
def server(monkeypatch):
    seen = []

    def post(session, url, json, timeout, allow_redirects):
        assert session.headers["X-API-Key"] == "test-only"
        assert not allow_redirects
        seen.append(json)
        return fake_png(json)

    monkeypatch.setenv("ZIMAGE_API_KEY", "test-only")
    monkeypatch.setattr(benchmark, "wait_ready", lambda *args: None)
    monkeypatch.setattr(requests.Session, "post", post)
    return seen


def run(folder, steps, *more):
    return benchmark.main(
        [
            "--out",
            str(folder),
            "--steps",
            str(steps),
            "--resolutions",
            "64x64",
            "--warmup",
            "1",
            *more,
        ]
    )


def test_roundtrip(tmp_path, server):
    a, b = tmp_path / "ref", tmp_path / "test"
    assert run(a, 9, "--suite") == 0
    assert len(server) == 31
    assert run(b, 6, "--suite") == 0
    text = (a / "report.json").read_text()
    assert "test-only" not in text
    report = json.loads(text)
    assert len(report["samples"]) == report["summary"]["64x64"]["attempts"] == 30
    assert len(report["warmup"]) == 1
    assert len({r["request"]["prompt"] for r in report["samples"]}) == 10
    assert {r["request"]["seed"] for r in report["samples"]} == {42, 43, 44}

    target = compare(a, b, tmp_path / "review")
    data = json.loads(
        target.read_text().split("const data = ", 1)[1].split(";\n", 1)[0]
    )
    assert len(data["pairs"]) == 30
    for i, pair in enumerate(data["pairs"]):
        for j in (0, 1):
            with Image.open(target.parent / "pairs" / f"{i}-{j}.png") as image:
                assert image.getpixel((0, 0))[0] == (6 if j == pair["candidate"] else 9)
    assert data["baseline"]["profile"]["Precision"] is None
    assert data["candidate"]["profile"]["Steps"] == "6"
    with pytest.raises(FileExistsError):
        compare(a, b, tmp_path / "review")


def test_custom_prompt_and_failed_request(tmp_path, server, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    bad = "</script><script>alert(1)</script>"
    run(a, 9, "--prompt", bad)
    run(b, 6, "--prompt", bad)
    result = compare(a, b, tmp_path / "safe").read_text()
    assert bad not in result and result.count("</script>") == 1
    calls = iter([None, requests.Timeout(), 429, None])

    def post(session, url, json, **kw):
        error = next(calls)
        if isinstance(error, Exception):
            raise error
        if error:
            return SimpleNamespace(status_code=error, content=b"")
        return fake_png(json)

    monkeypatch.setattr(requests.Session, "post", post)
    c = tmp_path / "c"
    assert run(c, 6, "--prompt", bad) == 1
    data = json.loads((c / "report.json").read_text())
    assert data["summary"]["64x64"]["failure_rate"] == 2 / 3
    assert (
        data["samples"][-1]["sha256"]
        == hashlib.sha256((c / "64x64-0002.png").read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="failed requests"):
        compare(a, c, tmp_path / "invalid")


@pytest.mark.parametrize(
    "case", ["missing", "upscaled", "seed", "prompt", "png", "mixed"]
)
def test_reject_unmatched_or_changed_samples(tmp_path, server, case):
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, 9)
    run(b, 6)
    target = b / "report.json"
    report = json.loads(target.read_text())
    row = report["samples"][0]
    if case == "missing":
        del row["actual"]["Native-Size"]
    if case == "upscaled":
        row["actual"]["Native-Size"] = "48x48"
    if case == "seed":
        row["actual"]["Seed"] = None
    if case == "prompt":
        row["request"]["prompt"] = "Different"
    if case == "png":
        (b / row["file"]).write_bytes(b"changed")
    if case == "mixed":
        row["actual"]["Precision"] = "fp8"
    target.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        compare(a, b, tmp_path / "review")


def test_statistics():
    rows = [{"seconds": i / 10} for i in range(1, 21)] + [
        {"seconds": 0.1, "error": "HTTP 429"}
    ]
    stats = benchmark.summarize(rows)
    assert stats["p50"] == 1.05 and stats["p95"] == 1.9
    assert stats["within_2s"] == 20 and stats["failed"] == 1
    assert "p95" not in benchmark.summarize(rows[-1:])


def test_reject_invalid_images(tmp_path, monkeypatch, server):
    def post(*args, **kwargs):
        return SimpleNamespace(status_code=200, content=b"Not a PNG", headers={})

    monkeypatch.setattr(requests.Session, "post", post)
    assert run(tmp_path / "invalid", 6) == 1
    assert not list((tmp_path / "invalid").glob("*.png"))


@pytest.mark.parametrize("field", ["Seed", "Steps", "Model"])
def test_mismatch_counts_as_failure(tmp_path, monkeypatch, server, field):
    def post(session, url, json, **kwargs):
        response = fake_png(json)
        response.headers[f"X-{field}"] = "unexpected"
        return response

    monkeypatch.setattr(requests.Session, "post", post)
    target = tmp_path / "mismatch"
    assert run(target, 9) == 1
    report = json.loads((target / "report.json").read_text())
    assert report["summary"]["64x64"]["failed"] == 3
    assert report["warmup"][0]["error"] == f"X-{field} mismatch"
