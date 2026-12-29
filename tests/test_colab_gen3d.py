"""Unit & mock tests for Google AI Ultra Colab Hunyuan3D-2.1 offloading (headless CLI + HTTP fallback)."""

from __future__ import annotations

import ast
import http.server
import io
import json
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "_tools"))
import gen3d_client  # noqa: E402


def _make_minimal_glb() -> bytes:
    """Construct a minimal syntactically valid glTF 2.0 binary header for transport tests."""
    js = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    pad = (4 - (len(js) % 4)) % 4
    js_padded = js + b" " * pad
    total_len = 12 + 8 + len(js_padded)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk = struct.pack("<II", len(js_padded), 0x4E4F534A) + js_padded
    return header + chunk


def test_colab_notebook_and_remote_runner_valid_python_syntax() -> None:
    nb_path = REPO_ROOT / "_tools" / "colab" / "hunyuan3d_worker.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "A100"

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"hunyuan3d_worker_cell_{idx + 1}.py")

    runner_path = REPO_ROOT / "_tools" / "colab" / "run_hunyuan3d_job.py"
    assert runner_path.is_file()
    ast.parse(runner_path.read_text(encoding="utf-8"), filename="run_hunyuan3d_job.py")


def test_colab_config_save_and_load_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env.colab"
    monkeypatch.delenv("AF_GEN3D_URL", raising=False)
    monkeypatch.delenv("AF_GEN3D_KEY", raising=False)

    gen3d_client.save_colab_config("https://example.trycloudflare.com/", "secret-token-123", env_path=env_file)
    url, key = gen3d_client.load_colab_config(env_path=env_file)
    assert url == "https://example.trycloudflare.com"
    assert key == "secret-token-123"

    monkeypatch.setenv("AF_GEN3D_URL", "https://env.trycloudflare.com/")
    url2, key2 = gen3d_client.load_colab_config(env_path=env_file)
    assert url2 == "https://env.trycloudflare.com"
    assert key2 == "secret-token-123"

    url3, key3 = gen3d_client.load_colab_config("https://cli.trycloudflare.com", "cli-key", env_path=env_file)
    assert url3 == "https://cli.trycloudflare.com"
    assert key3 == "cli-key"


def test_prepare_reference_image_pads_square(tmp_path: Path) -> None:
    src = tmp_path / "rect.png"
    Image.new("RGB", (400, 800), (220, 225, 230)).save(src)
    png_bytes, sha = gen3d_client.prepare_reference_image(src, pad_square=True, max_side=512, margin_ratio=0.10)
    assert len(sha) == 64
    with Image.open(io.BytesIO(png_bytes)) as im:
        assert im.size == (512, 512)


def test_headless_colab_batch_lifecycle_and_auto_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected_glb = _make_minimal_glb()
    calls: list[list[str]] = []
    uploaded_manifests: list[dict[str, Any]] = []

    def fake_run(
        cmd: list[str],
        *,
        input: str | None = None,
        text: bool = True,
        capture_output: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        sub = cmd[1]
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 1, "", "not found")
        if sub == "upload":
            local_p, remote_p = Path(cmd[4]), cmd[5]
            if remote_p.endswith("manifest.json"):
                uploaded_manifests.append(json.loads(local_p.read_text(encoding="utf-8")))
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        if sub == "download":
            remote_p, local_p = cmd[4], Path(cmd[5])
            local_p.parent.mkdir(parents=True, exist_ok=True)
            if remote_p.endswith("results.json"):
                payload = {
                    "gpu": {"gpu_name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0},
                    "results": [
                        {"id": "yami", "shape_seconds": 18.2, "paint_seconds": 41.0, "total_seconds": 59.2},
                        {"id": "katana", "shape_seconds": 12.1, "paint_seconds": 30.0, "total_seconds": 42.1},
                    ],
                }
                local_p.write_text(json.dumps(payload), encoding="utf-8")
            else:
                local_p.write_bytes(expected_glb)
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(subprocess, "run", fake_run)

    img1 = tmp_path / "yami.png"
    img2 = tmp_path / "katana.png"
    Image.new("RGB", (256, 512), (210, 210, 210)).save(img1)
    Image.new("RGB", (256, 256), (200, 200, 200)).save(img2)

    out1 = tmp_path / "assets" / "yami" / "02_generate" / "raw_unrigged.glb"
    out2 = tmp_path / "assets" / "katana" / "02_generate" / "raw_unrigged.glb"

    metas = gen3d_client.run_colab_batch(
        [
            {"id": "yami", "image": str(img1), "out": str(out1), "face_count": 32000, "octree_resolution": 384},
            {"id": "katana", "image": str(img2), "out": str(out2), "face_count": 12000, "octree_resolution": 256},
        ],
        gpu="A100",
        session="af-test",
        keep_alive=False,
        colab_bin="/usr/local/bin/colab",
    )

    assert len(metas) == 2
    assert out1.read_bytes() == expected_glb
    assert out2.read_bytes() == expected_glb
    assert (out1.parent / "gen3d_meta.json").is_file()
    assert metas[0]["transport"] == "google-colab-cli"
    assert metas[0]["colab_gpu"] == "A100"
    assert metas[0]["remote_metrics"]["total_seconds"] == 59.2

    # Verify exact sequence: status -> new A100 --high-mem -> mkdir exec -> uploads -> runner exec -> downloads -> stop
    subcmds = [c[1] for c in calls]
    assert subcmds[0] == "status"
    assert calls[1] == ["/usr/local/bin/colab", "new", "-s", "af-test", "--gpu", "A100", "--high-mem"]
    assert subcmds[2] == "exec"  # remote mkdir
    assert subcmds.count("upload") == 4  # 2 images + 1 manifest + 1 runner script
    assert subcmds[-1] == "stop"
    assert calls[-1] == ["/usr/local/bin/colab", "stop", "-s", "af-test"]
    assert len(uploaded_manifests) == 1
    assert [j["id"] for j in uploaded_manifests[0]["jobs"]] == ["yami", "katana"]


def test_headless_colab_auto_teardown_on_exec_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        *,
        input: str | None = None,
        text: bool = True,
        capture_output: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        sub = cmd[1]
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 1, "", "not found")
        if sub == "exec" and "-f" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="CUDA OOM")
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    monkeypatch.setattr(subprocess, "run", fake_run)

    img = tmp_path / "hero.png"
    Image.new("RGB", (128, 128), (220, 220, 220)).save(img)
    out = tmp_path / "raw_unrigged.glb"

    with pytest.raises(subprocess.CalledProcessError):
        gen3d_client.run_colab_batch(
            [{"id": "hero", "image": str(img), "out": str(out)}],
            gpu="L4",
            session="af-fail-test",
            keep_alive=False,
            colab_bin="/usr/local/bin/colab",
        )

    # Guarantee VM was torn down even though remote script failed!
    assert calls[-1] == ["/usr/local/bin/colab", "stop", "-s", "af-fail-test"]


def test_gen3d_client_end_to_end_mock_http_server(tmp_path: Path) -> None:
    expected_key = "ultra-secret-test-key"
    expected_glb = _make_minimal_glb()
    received: dict[str, object] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/docs":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/generate":
                self.send_response(404)
                self.end_headers()
                return
            auth = self.headers.get("Authorization")
            if auth != f"Bearer {expected_key}":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b"unauthorized")
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received["payload"] = body
            self.send_response(200)
            self.send_header("Content-Type", "model/gltf-binary")
            self.end_headers()
            self.wfile.write(expected_glb)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        ok, msg = gen3d_client.check_worker(base_url, expected_key)
        assert ok, msg

        img_path = tmp_path / "concept.png"
        Image.new("RGB", (256, 384), (200, 210, 220)).save(img_path)
        out_glb = tmp_path / "02_generate" / "raw_unrigged.glb"

        meta = gen3d_client.generate_glb(
            url=base_url,
            key=expected_key,
            image_path=img_path,
            out_glb=out_glb,
            face_count=28000,
            octree_resolution=320,
            seed=99,
        )
        assert out_glb.is_file()
        assert out_glb.read_bytes() == expected_glb
        assert meta["params"]["face_count"] == 28000
        assert meta["params"]["octree_resolution"] == 320
        assert received["payload"]["image"].startswith("data:image/png;base64,")  # type: ignore[index]
        assert received["payload"]["texture"] is True  # type: ignore[index]

        meta_text = (out_glb.parent / "gen3d_meta.json").read_text(encoding="utf-8")
        assert expected_key not in meta_text
    finally:
        server.shutdown()
        server.server_close()
