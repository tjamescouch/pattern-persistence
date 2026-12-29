"""Headless Chrome + local HTTP fixture server harness for WebGPU WGSL & UI workbench verification."""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SOFTWARE_GPU_FLAGS = [
    ["--use-webgpu-adapter=swiftshader", "--enable-features=Vulkan", "--use-vulkan=swiftshader", "--disable-vulkan-surface"],
    ["--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    ["--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface", "--ignore-gpu-blocklist"],
]


def find_chrome() -> Optional[str]:
    env = os.environ.get("CHROME")
    if env and os.path.exists(env):
        return env
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    if os.path.exists(MAC_CHROME):
        return MAC_CHROME
    return None


def run_chrome_page(
    page_rel_url: str,
    *,
    jobs: Optional[Dict[str, Any]] = None,
    virtual_files: Optional[Dict[str, bytes]] = None,
    timeout: float = 120.0,
    want_webgpu: bool = False,
) -> Dict[str, Any]:
    chrome_bin = find_chrome()
    if not chrome_bin:
        raise RuntimeError("Chrome binary not found")

    if os.environ.get("LLMRI_SOFTWARE_GPU") and want_webgpu:
        last_out: Dict[str, Any] = {}
        for sflags in SOFTWARE_GPU_FLAGS:
            out = _run_once(
                chrome_bin,
                page_rel_url,
                jobs=jobs or {},
                virtual_files=virtual_files or {},
                timeout=timeout,
                extra_flags=["--no-sandbox", *sflags],
            )
            last_out = out
            if out.get("webgpuAdapter") and not out.get("gpuCrashed"):
                return out
        return last_out

    extra = ["--no-sandbox"] if os.environ.get("LLMRI_SOFTWARE_GPU") or os.environ.get("CI") else []
    return _run_once(
        chrome_bin,
        page_rel_url,
        jobs=jobs or {},
        virtual_files=virtual_files or {},
        timeout=timeout,
        extra_flags=extra,
    )


def _run_once(
    chrome_bin: str,
    page_rel_url: str,
    *,
    jobs: Dict[str, Any],
    virtual_files: Dict[str, bytes],
    timeout: float,
    extra_flags: list[str],
) -> Dict[str, Any]:
    done = threading.Event()
    answer: Dict[str, Any] = {}

    class Handler(http.server.SimpleHTTPRequestHandler):
        extensions_map = {
            **http.server.SimpleHTTPRequestHandler.extensions_map,
            ".mjs": "text/javascript",
            ".safetensors": "application/octet-stream",
        }

        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def log_message(self, *_args):
            pass

        def do_GET(self):
            clean_path = self.path.split("?", 1)[0]
            if clean_path == "/__jobs__":
                body = json.dumps(jobs).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if clean_path in virtual_files:
                blob = virtual_files[clean_path]
                self.send_response(200)
                ctype = (
                    "text/html; charset=utf-8"
                    if clean_path.endswith(".html")
                    else "application/json"
                    if clean_path.endswith(".json")
                    else "application/octet-stream"
                )
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(blob)
                return
            return super().do_GET()

        def do_POST(self):
            if self.path.split("?", 1)[0] == "/__report__":
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                answer.update(payload)
                self.send_response(204)
                self.end_headers()
                done.set()
                return
            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    flags = [
        "--headless=new",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-timer-throttling",
        "--enable-unsafe-webgpu",
        *extra_flags,
    ]
    url = f"http://127.0.0.1:{server.server_port}/{page_rel_url.lstrip('/')}"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_profile:
        proc = subprocess.Popen(
            [chrome_bin, *flags, f"--user-data-dir={tmp_profile}", url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            if not done.wait(timeout):
                raise TimeoutError(f"Headless Chrome timed out after {timeout}s on {page_rel_url}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.shutdown()

    if "fatalError" in answer:
        raise RuntimeError(answer["fatalError"])
    return answer
