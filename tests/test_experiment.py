import json
from unittest.mock import MagicMock

import pytest

from scripts import experiment as e


def test_plan_only(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("preview should not start any process")

    monkeypatch.setattr(e.subprocess, "Popen", unexpected)
    assert e.main(["--out", str(tmp_path / "trial")]) == 0
    preview = capsys.readouterr().out
    assert "baseline" in preview and "compiled" in preview and "fp8" not in preview
    assert e.main(["--profiles", "nitro", "six", "fp8", "compiled"]) == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", [None, "reduce-overhead", "max-autotune"])
def test_compile_mode_only_applies_to_compiled_profiles(mode, capsys):
    args = ["--profiles", "compiled", "fp8", "six-bf16", "six", "nitro"]
    if mode:
        args.extend(["--compile", mode])
    assert e.main(args) == 0
    plan = capsys.readouterr().out.splitlines()[:6]
    actual = [row.split(" · ")[3] for row in plan]
    assert actual == ["0", *([mode or "default"] * 4), "0"]


def test_six_step_profiles_only_differ_in_precision():
    assert e.PROFILES["six-bf16"] == (e.TURBO, "bf16", "default", 6)
    assert e.PROFILES["six"] == (e.TURBO, "fp8-dynamic", "default", 6)


def test_env_isolation(monkeypatch, tmp_path):
    for name in [
        "ZIMAGE_TRT_VAE",
        "ZIMAGE_UPSCALER",
        "ZIMAGE_LORA_PATH",
        "SDCPP_LLM_PATH",
        "ZIMAGE_API_KEY",
        "UVICORN_RELOAD",
    ]:
        monkeypatch.setenv(name, "force")
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", str(tmp_path))
    env = e.environment(e.BASE, 12028)
    assert env["ZIMAGE_UPSCALER"] == env["ZIMAGE_TRT_VAE"] == "0"
    assert env["ZIMAGE_LORA_PATH"] == env["SDCPP_LLM_PATH"] == ""
    assert env["ZIMAGE_PRECISION"] == "bf16" and env["ZIMAGE_PORT"] == "12028"
    assert "UVICORN_RELOAD" not in env
    assert env["ZIMAGE_MODEL_DIR"] == str(tmp_path)
    assert env["ZIMAGE_API_KEY"] not in (
        "force",
        e.environment(e.BASE, 12028)["ZIMAGE_API_KEY"],
    )


def test_no_connection_when_port_busy(tmp_path, monkeypatch):
    sock = MagicMock()
    sock.return_value.__enter__.return_value.bind.side_effect = OSError("occupied")
    monkeypatch.setattr(e.socket, "socket", sock)
    proc = MagicMock()
    monkeypatch.setattr(e.subprocess, "Popen", proc)
    with pytest.raises(OSError, match="occupied"):
        e.run_group(e.BASE, tmp_path, 12028)
    proc.assert_not_called()


@pytest.mark.parametrize("error", [KeyboardInterrupt, TimeoutError])
def test_interrupted_warmup_stops_own_server(tmp_path, monkeypatch, error):
    monkeypatch.setattr(e.socket, "socket", MagicMock())
    proc = MagicMock()
    server = proc.return_value
    server.poll.return_value = None
    server.wait.side_effect = [e.subprocess.TimeoutExpired("server", 15), 0]
    monkeypatch.setattr(e.subprocess, "Popen", proc)
    monkeypatch.setattr(e, "wait_ready", MagicMock(side_effect=error))
    with pytest.raises(error):
        e.run_group(e.BASE, tmp_path, 12028)
    assert proc.call_args.args[0][:10] == [
        e.sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "12028",
        "--workers",
        "1",
    ]
    server.terminate.assert_called_once()
    server.kill.assert_called_once()


def test_server_crash_aborts_before_client(tmp_path, monkeypatch):
    monkeypatch.setattr(e.socket, "socket", MagicMock())
    proc = MagicMock()
    proc.return_value.poll.return_value = 1
    monkeypatch.setattr(e.subprocess, "Popen", proc)
    with pytest.raises(RuntimeError, match="exited"):
        e.run_group(e.BASE, tmp_path, 12028)
    proc.assert_called_once()
    proc.return_value.terminate.assert_not_called()


def test_client_failure_closes_server(tmp_path, monkeypatch):
    monkeypatch.setattr(e.socket, "socket", MagicMock())
    server, client = MagicMock(), MagicMock()
    server.poll.return_value = None
    client.poll.return_value = client.returncode = 1
    proc = MagicMock(side_effect=[server, client])
    monkeypatch.setattr(e.subprocess, "Popen", proc)
    monkeypatch.setattr(e, "wait_ready", MagicMock())
    with pytest.raises(e.subprocess.CalledProcessError):
        e.run_group(e.BASE, tmp_path, 12028)
    server.terminate.assert_called_once()
    client.terminate.assert_not_called()
    assert (
        proc.call_args.kwargs["env"]["ZIMAGE_API_KEY"]
        == proc.call_args_list[0].kwargs["env"]["ZIMAGE_API_KEY"]
    )


def test_ready_timeout(monkeypatch):
    monkeypatch.setattr(e.time, "monotonic", MagicMock(side_effect=[0, 2]))
    with pytest.raises(TimeoutError):
        e.wait_ready(MagicMock(), "http://127.0.0.1", e.TURBO, 1)


def test_model_path_and_review(tmp_path, monkeypatch):
    model = tmp_path / e.TURBO
    model.mkdir()
    (model / "model_index.json").write_text("{}")
    monkeypatch.setenv("ZIMAGE_MODEL_DIR", str(tmp_path))
    groups = MagicMock(return_value={"count": 30})
    compare = MagicMock()
    monkeypatch.setattr(e, "run_group", groups)
    monkeypatch.setattr(e.compare, "compare", compare)
    out = tmp_path / "run"
    assert e.main(["--out", str(out), "--run"]) == 0
    assert groups.call_count == 2
    compare.assert_called_once_with(
        out / "baseline", out / "compiled", out / "review-compiled"
    )


def test_only_declared_profile_accepted(tmp_path):
    info = {
        "Model": "nitrofusion2",
        "Precision": "bf16",
        "Adapter": "nf2-dedistill",
        "Compile": "off",
        "VAE": "tiled",
        "Steps": "2",
        "Attention": "native",
        "Native-Size": "1024x1024",
        "Peak-VRAM-MiB": "12345",
    }
    row = {"actual": info, "seconds": 2.1}
    report = {"samples": [row] * 30, "warmup": [row] * 2, "suite": True}
    (tmp_path / "report.json").write_text(json.dumps(report))
    stats = e.verify(tmp_path, ("nitro", *e.PROFILES["nitro"]))
    assert stats["within_2s"] == 0 and stats["peak_allocated_mib"] == 12345
    with pytest.raises(ValueError):
        e.verify(tmp_path, e.BASE)
