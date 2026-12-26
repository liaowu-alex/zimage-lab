"""Exercise the style study offline, including the benchmark client and comparisons."""

import hashlib
import json
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from scripts import benchmark, experiment
from tests.test_benchmark import fake_png


def test_styles_preview(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(experiment, "run_group", MagicMock(side_effect=AssertionError))
    for profiles in ([], ["--profiles", "fp8", "six"]):
        assert (
            experiment.main(["--styles", "--out", str(tmp_path / "run"), *profiles])
            == 0
        )
        plan = capsys.readouterr().out.splitlines()
        assert plan[:3] == [
            "baseline · zimage-turbo · bf16 · 0 · 9",
            "fp8 · zimage-turbo · fp8-dynamic · default · 9",
            "six · zimage-turbo · fp8-dynamic · default · 6",
        ]
        assert "2 warmups and 10 generated images at seed 42" in plan[3]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "option",
    ["--seed 43", "--runs 3", "--warmup 1", "--resolutions 512x512", "--suite"],
)
def test_reject_mismatched_style_options(option, monkeypatch):
    monkeypatch.setattr(benchmark, "wait_ready", MagicMock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        benchmark.main(["--styles", *option.split()])
    assert error.value.code == 2


def test_styles_round_trip(tmp_path, monkeypatch):
    @contextmanager
    def child(args, env, **kwargs):
        if args[0] == "-m":
            yield MagicMock()
            return

        def post(session, url, json, **kwargs):
            response = fake_png(json)
            response.headers.update(
                {
                    "X-Precision": env["ZIMAGE_PRECISION"],
                    "X-Compile": "off"
                    if env["ZIMAGE_TORCH_COMPILE"] == "0"
                    else "default",
                    "X-VAE": "tiled",
                    "X-Attention": "native",
                    "X-Adapter": "none",
                }
            )
            return response

        monkeypatch.setattr(benchmark.requests.Session, "post", post)
        client = MagicMock()
        client.poll.return_value = client.returncode = benchmark.main(args[1:])
        yield client

    monkeypatch.setattr(experiment, "child", child)
    monkeypatch.setattr(experiment.socket, "socket", MagicMock())
    monkeypatch.setattr(experiment, "wait_ready", MagicMock())
    monkeypatch.setattr(benchmark, "wait_ready", MagicMock())
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", str(tmp_path))
    (tmp_path / experiment.TURBO).mkdir()
    (tmp_path / experiment.TURBO / "model_index.json").write_text("{}")
    out = tmp_path / "styles"
    assert (
        experiment.main(
            ["--styles", "--profiles", "fp8", "six", "--run", "--out", str(out)]
        )
        == 0
    )
    for name in ("baseline", "fp8", "six"):
        report = json.loads((out / name / "report.json").read_text())
        assert len(report["warmup"]) == 2
        assert len(report["samples"]) == len(list((out / name).glob("*.png"))) == 10
        assert {row["request"]["seed"] for row in report["samples"]} == {42}
        prompts = [row["request"]["prompt"] for row in report["samples"]]
        raw = json.dumps(prompts, ensure_ascii=False, separators=(",", ":")).encode()
        assert (
            hashlib.sha256(raw).hexdigest()
            == "99678566c2c1d0157ca546ffdb31e11ed91f000daf523beeca449f8e2e1fa0d6"
        )
        if name != "baseline":
            assert (out / f"review-{name}" / "index.html").is_file()

    folder = out / "baseline"
    with pytest.raises(ValueError):
        experiment.verify(folder, experiment.BASE)  # Not a full 30-image benchmark.
    path = folder / "report.json"
    original = path.read_text()
    for change in (
        lambda r: r["samples"].pop(),
        lambda r: r["samples"].reverse(),
        lambda r: r["warmup"].pop(),
        lambda r: r["samples"][0]["actual"].update(Seed="43"),
        lambda r: r["samples"][0]["request"].update(prompt="changed"),
    ):
        result = json.loads(original)
        change(result)
        path.write_text(json.dumps(result))
        with pytest.raises(ValueError):
            experiment.verify(folder, experiment.BASE, styles=True)
