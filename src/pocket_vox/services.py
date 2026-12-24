"""Auto-start and lifecycle management for local LLM (llama-server) and ASR (nemo-speech)."""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from pocket_vox.config import AppConfig


class ServiceStartupError(RuntimeError):
    """Raised with actionable setup instructions when a required service cannot start."""


def _parse_host_port(url: str, default_port: int) -> tuple[str, int]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else default_port)
    return host, port


def _is_port_open(host: str, port: int, timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _resolve_executable(bin_name: str) -> str | None:
    candidate = Path(bin_name)
    if candidate.is_file():
        return str(candidate)
    return shutil.which(bin_name)


def _resolve_llama_model(cfg: AppConfig) -> str | None:
    if cfg.services.llama_model_path:
        p = Path(cfg.services.llama_model_path)
        if p.is_file():
            return str(p)
        return None
    fallback = Path(cfg.llm.model)
    if fallback.is_file():
        return str(fallback)
    return None


class ServerManager:
    """Ensures local ASR and LLM servers are running, spawning them if configured."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._procs: list[tuple[str, subprocess.Popen]] = []

        self._lock = threading.Lock()
        self._stopping = threading.Event()

    def check_running(self) -> None:
        if self._stopping.is_set():
            raise ServiceStartupError("Startup cancelled")

    def _spawn(self, name: str, cmd: list[str]) -> subprocess.Popen:
        # Register each child before shutdown can take ownership of the list.
        with self._lock:
            self.check_running()
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._procs.append((name, proc))
            return proc

    def ensure_asr(self) -> None:
        host, port = _parse_host_port(self.cfg.asr.url, 8001)
        if _is_port_open(host, port):
            print(f"[init] ASR already running on {host}:{port}")
            return

        if not self.cfg.services.auto_start:
            raise ServiceStartupError(
                f"ASR server is not running on {host}:{port} and auto_start is disabled.\n"
                f"Start it manually:\n"
                f"  nemo-speech serve --asr-model {self.cfg.asr.model} "
                f"--device {self.cfg.services.nemo_device} --port {port} "
                f"--threads {self.cfg.services.nemo_threads}"
            )

        exe = _resolve_executable(self.cfg.services.nemo_bin)
        if exe is None:
            raise ServiceStartupError(
                f"ASR server is not running on {host}:{port}, and '{self.cfg.services.nemo_bin}' "
                "was not found on PATH.\n"
                "Install nemo-speech (or set services.nemo_bin / NEMO_BIN in config.toml), "
                "or start an OpenAI-compatible realtime ASR server manually on that port."
            )

        cmd = [
            exe,
            "serve",
            "--asr-model",
            self.cfg.asr.model,
            "--device",
            self.cfg.services.nemo_device,
            "--port",
            str(port),
            "--threads",
            str(self.cfg.services.nemo_threads),
        ]
        print(f"[init] Starting nemo-speech on {host}:{port}...")
        proc = self._spawn("nemo-speech", cmd)
        self._wait_for_port("nemo-speech", proc, host, port)

    def ensure_llm(self) -> None:
        host, port = _parse_host_port(self.cfg.llm.url, 8080)
        if _is_port_open(host, port):
            print(f"[init] LLM already running on {host}:{port}")
            return

        if not self.cfg.services.auto_start:
            raise ServiceStartupError(
                f"LLM server is not running on {host}:{port} and auto_start is disabled.\n"
                "Start your OpenAI-compatible LLM server (e.g. llama-server) on that port."
            )

        exe = _resolve_executable(self.cfg.services.llama_bin)
        if exe is None:
            raise ServiceStartupError(
                f"LLM server is not running on {host}:{port}, and '{self.cfg.services.llama_bin}' "
                "was not found on PATH.\n"
                "Install llama.cpp / llama-server (or set services.llama_bin / LLAMA_BIN in config.toml), "
                "or start your LLM server manually on that port."
            )

        model_path = _resolve_llama_model(self.cfg)
        if model_path is None:
            raise ServiceStartupError(
                f"LLM server is not running on {host}:{port}, and no local GGUF model path is configured.\n"
                "Set services.llama_model_path in config.toml (or LLAMA_MODEL_PATH env var) to your .gguf file, "
                "or start llama-server manually before launching Pocket Vox."
            )

        cmd = [
            exe,
            "--model",
            model_path,
            "--no-mmproj",
            "-ngl",
            str(self.cfg.services.llama_ngl),
            "--port",
            str(port),
            "--ctx-size",
            str(self.cfg.services.llama_ctx_size),
            "--parallel",
            "1",
            "-fa",
            "on",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "-b",
            "2048",
            "-ub",
            "1024",
            "--temp",
            "1.0",
            "--top-p",
            "0.95",
            "--top-k",
            "64",
            "--reasoning",
            "off",
            "--no-mmap",
        ]
        print(f"[init] Starting llama-server on {host}:{port}...")
        proc = self._spawn("llama-server", cmd)
        self._wait_for_port("llama-server", proc, host, port)
        self._wait_for_http_health("llama-server", proc, f"http://{host}:{port}/health")

    def _wait_for_port(
        self, name: str, proc: subprocess.Popen, host: str, port: int
    ) -> None:
        deadline = time.monotonic() + self.cfg.services.startup_timeout_s
        while time.monotonic() < deadline:
            self.check_running()
            if proc.poll() is not None:
                raise ServiceStartupError(
                    f"{name} exited early with code {proc.returncode}. "
                    "Check its model path/arguments or run it manually in a terminal to see logs."
                )
            if _is_port_open(host, port):
                return
            self._stopping.wait(0.25)
        raise ServiceStartupError(
            f"Timed out waiting for {name} to listen on {host}:{port}."
        )

    def _wait_for_http_health(
        self, name: str, proc: subprocess.Popen, health_url: str
    ) -> None:
        deadline = time.monotonic() + self.cfg.services.startup_timeout_s
        while time.monotonic() < deadline:
            self.check_running()
            if proc.poll() is not None:
                raise ServiceStartupError(
                    f"{name} exited early with code {proc.returncode} while loading the model."
                )
            try:
                resp = requests.get(health_url, timeout=1.0)
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                pass
            self._stopping.wait(0.3)
        raise ServiceStartupError(
            f"Timed out waiting for {name} health check at {health_url}."
        )

    def stop(self) -> None:
        """Terminate any server processes spawned by this manager."""
        self._stopping.set()
        with self._lock:
            owned, self._procs = self._procs, []
        for name, proc in reversed(owned):
            try:
                if proc.poll() is not None:
                    continue
                print(f"[exit] Stopping {name}...")
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"[warn] Could not stop {name}: {exc}")
