"""External service clients: ASR, streaming LLM chat, and Kokoro TTS."""

from __future__ import annotations

import ctypes
import json
import queue
import re
import sysconfig
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode, urlparse, urlunparse

import numpy as np
import onnxruntime as ort
import requests
from kokoro_onnx import Kokoro
from websockets.sync.client import connect as ws_connect

from pocket_vox.config import DEFAULT_SYSTEM_PROMPT, ASRConfig, LLMConfig, ProfileConfig, TTSConfig


KOKORO_ASSET_URLS = {
    "kokoro-v1.0.onnx": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/kokoro-v1.0.onnx"
    ),
    "voices-v1.0.bin": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
        "model-files-v1.0/voices-v1.0.bin"
    ),
}


def _download_file(url: str, dest: Path) -> None:
    """Download a file atomically via a .part temporary file with progress output."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.part")
    print(f"[init] Downloading {dest.name} from {url} ...")

    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            downloaded = 0
            next_report_mb = 10

            with tmp_path.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)
                    mb = downloaded / (1024 * 1024)
                    if mb >= next_report_mb:
                        if total:
                            pct = downloaded * 100 / total
                            print(f"[init]   {dest.name}: {mb:.1f} MB ({pct:.0f}%)")
                        else:
                            print(f"[init]   {dest.name}: {mb:.1f} MB")
                        next_report_mb += 10

        tmp_path.replace(dest)
        print(f"[init] Saved {dest}")
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def ensure_kokoro_asset(path: Path, label: str) -> None:
    """Ensure a Kokoro model/voices file exists, downloading known v1.0 assets if missing."""
    if path.is_file():
        return
    url = KOKORO_ASSET_URLS.get(path.name)
    if url is None:
        raise FileNotFoundError(
            f"Kokoro {label} not found at {path}. "
            "Set KOKORO_MODEL / KOKORO_VOICES or tts.model_path / tts.voices_path in config.toml."
        )
    _download_file(url, path)


def register_nvidia_dlls() -> None:
    """Preload ONNX Runtime and cuDNN DLLs from the Python environment."""
    ort.preload_dlls()
    site = Path(sysconfig.get_paths()["purelib"])
    cudnn_bin = site / "nvidia" / "cudnn" / "bin"
    if cudnn_bin.is_dir():
        for dll in cudnn_bin.glob("cudnn*.dll"):
            try:
                ctypes.CDLL(str(dll))
            except Exception as exc:
                print(f"[dll] failed {dll.name}: {exc}")


class KokoroTTS:
    """Kokoro ONNX text-to-speech wrapper with configurable execution provider."""

    sample_rate: int | None = None

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        ensure_kokoro_asset(cfg.model_path, "model")
        ensure_kokoro_asset(cfg.voices_path, "voices file")

        if cfg.device in {"auto", "cuda"}:
            register_nvidia_dlls()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        options = ort.SessionOptions()
        if "CUDAExecutionProvider" in providers and "CUDAExecutionProvider" in ort.get_available_providers():
            # Variable speech lengths can make a cached allocation pattern
            # trigger another 512 MiB CUDA arena extension.
            options.enable_mem_pattern = False
        session = ort.InferenceSession(str(cfg.model_path), sess_options=options, providers=providers)
        active = session.get_providers()
        print(f"[init] Kokoro providers: {active}")
        if cfg.device == "cuda" and "CUDAExecutionProvider" not in active:
            raise RuntimeError(f"CUDAExecutionProvider missing: {active}")

        self._kokoro = Kokoro.from_session(session, str(cfg.voices_path))
        self.has_timings = self._kokoro.has_timings
        # The voice archive reloads the selected array on each lookup.
        self._voice = self._kokoro.get_voice_style(cfg.voice)
        # Keep CUDA inference on the same thread across warmup and turns.
        self._worker = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro")
            if "CUDAExecutionProvider" in active else None
        )

    def close(self) -> None:
        if self._worker is not None:
            self._worker.shutdown(cancel_futures=True)

    def warmup(self) -> None:
        """Run a short synthesis pass to warm up the ONNX runtime."""
        _, self.sample_rate = self.synthesize("Warm up.")

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize text into float32 mono audio samples and sample rate."""
        if self._worker is not None:
            return self._worker.submit(self._synthesize, text).result()
        return self._synthesize(text)

    def _synthesize(self, text: str) -> tuple[np.ndarray, int]:
        samples, sample_rate = self._kokoro.create(
            text, voice=self._voice, speed=self.cfg.speed,
            sentence_pause=max(0, self.cfg.sentence_pause_ms) / 1000,
            clause_pause=max(0, self.cfg.clause_pause_ms) / 1000,
        )
        return np.asarray(samples, dtype=np.float32), sample_rate


def _build_realtime_ws_url(base_url: str, model: str) -> str:
    """Convert an HTTP(S) base URL to the nemo-speech realtime ASR WebSocket URL."""
    parsed = urlparse(base_url.strip())
    scheme = "wss" if parsed.scheme == "https" else "ws"
    base_path = parsed.path.rstrip("/")
    ws_path = f"{base_path}/v1/audio/transcriptions/realtime"
    query = urlencode({"model": model}) if model else ""
    return urlunparse((scheme, parsed.netloc, ws_path, "", query, ""))


class RealtimeASRSession:
    """Streams PCM16 audio chunks over WebSocket and collects the final transcript."""

    def __init__(self, ws_url: str, timeout_s: float = 60.0, *, language: str = "") -> None:
        self.language = language.strip()
        self.ws_url = ws_url
        self.timeout_s = timeout_s
        self._send_q: queue.Queue[bytes | None] = queue.Queue()
        self._done_event = threading.Event()
        self._abort_event = threading.Event()
        self._ws = None
        self._ws_lock = threading.Lock()
        self._deltas: list[str] = []
        self._final_transcript: str | None = None
        self._error: BaseException | None = None

        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def send_audio(self, pcm_bytes: bytes) -> None:
        """Queue a raw PCM16 mono chunk for streaming (non-blocking)."""
        if not self._abort_event.is_set() and pcm_bytes:
            self._send_q.put(pcm_bytes)

    def _run(self) -> None:
        try:
            with ws_connect(self.ws_url, open_timeout=self.timeout_s) as ws:
                with self._ws_lock:
                    if self._abort_event.is_set():
                        return
                    self._ws = ws

                if self.language:
                    ws.send(json.dumps({
                        "type": "session.update",
                        "session": {"language": self.language},
                    }))
                reader = threading.Thread(target=self._read_loop, args=(ws,), daemon=True)
                reader.start()

                while not self._abort_event.is_set():
                    chunk = self._send_q.get()
                    if chunk is None:
                        if not self._abort_event.is_set():
                            ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                        break
                    ws.send(chunk)

                reader.join(timeout=self.timeout_s)
        except BaseException as exc:
            if not self._abort_event.is_set():
                self._error = exc
        finally:
            with self._ws_lock:
                self._ws = None
            self._done_event.set()

    def _read_loop(self, ws) -> None:
        try:
            for raw_msg in ws:
                if self._abort_event.is_set():
                    break
                if isinstance(raw_msg, bytes):
                    continue
                event = json.loads(raw_msg)
                etype = event.get("type", "")
                if etype in {
                    "conversation.item.input_audio_transcription.delta",
                    "transcription.delta",
                }:
                    delta = event.get("delta") or event.get("text") or ""
                    if delta:
                        self._deltas.append(delta)
                elif etype in {
                    "conversation.item.input_audio_transcription.completed",
                    "transcription.completed",
                }:
                    self._final_transcript = (
                        event.get("transcript") or event.get("text") or ""
                    ).strip()
                    self._done_event.set()
                    break
                elif etype in {
                    "conversation.item.input_audio_transcription.failed",
                    "error",
                }:
                    err = event.get("error", {})
                    msg = err.get("message") if isinstance(err, dict) else str(err)
                    self._error = RuntimeError(f"ASR error: {msg or event}")
                    self._done_event.set()
                    break
        except BaseException as exc:
            if not self._abort_event.is_set() and not self._done_event.is_set():
                self._error = exc
        finally:
            self._done_event.set()

    def finish(self) -> tuple[str, float]:
        """Commit the audio stream and wait for the final transcript + time from finish request."""
        t0 = time.perf_counter()
        self._send_q.put(None)
        if not self._done_event.wait(timeout=self.timeout_s):
            self.abort()
            raise TimeoutError("Timed out waiting for realtime ASR transcript.")
        if self._error is not None:
            raise self._error
        ms = (time.perf_counter() - t0) * 1000.0
        text = (
            self._final_transcript
            if self._final_transcript is not None
            else "".join(self._deltas).strip()
        )
        return text, ms

    def abort(self) -> None:
        """Cancel streaming and close the WebSocket immediately."""
        self._abort_event.set()
        self._send_q.put(None)
        with self._ws_lock:
            ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        self._done_event.set()


class ASRClient:
    """WebSocket client for nemo-speech realtime speech-to-text streaming."""

    def __init__(self, cfg: ASRConfig) -> None:
        self.cfg = cfg
        self.ws_url = _build_realtime_ws_url(cfg.url, cfg.model)

    def warmup(self, sample_rate: int, channels: int) -> None:
        """Open a brief realtime WebSocket session and commit silence to warm up ASR."""
        session = self.start_session()
        silent = np.zeros((sample_rate // 4) * channels, dtype=np.int16)
        session.send_audio(silent.tobytes())
        session.finish()
        print("[init] ASR ready (WebSocket realtime)")

    def start_session(self) -> RealtimeASRSession:
        """Start a new streaming ASR WebSocket session."""
        return RealtimeASRSession(
            self.ws_url, timeout_s=self.cfg.timeout_s, language=self.cfg.language
        )


class LLMClient:
    """Streaming client for OpenAI-compatible chat completion endpoints."""

    def __init__(
        self, cfg: LLMConfig, http: requests.Session, profile: ProfileConfig | None = None
    ) -> None:
        self.cfg = cfg
        self.http = http
        self.system_prompt = cfg.system_prompt
        self.profile_context = ""
        self._local = urlparse(cfg.url).hostname in {"localhost", "127.0.0.1", "::1"}
        self._prefill_lock = threading.Lock()
        if profile and self._local:
            self.profile_context = profile.context()
            self.system_prompt += self.profile_context

    def _spoken_request(self, question: str) -> str:
        if self.cfg.system_prompt != DEFAULT_SYSTEM_PROMPT:
            return question
        spoken = question.rsplit("\n\nQuestion: ", 1)[-1].lower()
        recognition = r"\b(?:are you familiar with|do you (?:know|recognize)) (?:this|that|the) .{0,60}problem[?.! ]*$"
        if re.search(recognition, spoken) and not re.search(r"\b(?:solve|explain|hint|solution)\b", spoken):
            return question + "\nJust confirm the problem name in one sentence. No hints."
        interactive = (
            r"\b(?:one step at a time|(?:take|walk|guide|teach) me .*?step by step|"
            r"(?:can you |please |^)(?:slow down(?: a bit)?(?=[.!?, ]*$| and )|go step by step))\b"
        )
        override = r"\b(?:all (?:the )?steps|full solution|don't|do not|every step|no questions)\b"
        if re.search(interactive, spoken) and not re.search(override, spoken):
            return question + (
                "\nTeach me interactively. Give me one concrete example and ask me ONE question "
                "about it. Stop before the next step."
            )
        return question

    def _messages(self, history: Sequence[tuple[str, str]], question: str) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        for user_msg, assistant_msg in history:
            messages.append({"role": "user", "content": self._spoken_request(user_msg)})
            messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": self._spoken_request(question)})
        return messages

    def _prime(self, http: requests.Session, history: Sequence[tuple[str, str]]) -> None:
        resp = http.post(
            self.cfg.url,
            json={
                "model": self.cfg.model,
                "messages": self._messages(history, "hi") if self._local else [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "stream": False,
            },
            allow_redirects=not self._local,
            timeout=self.cfg.timeout_s,
        )
        resp.raise_for_status()

    def warmup(self) -> None:
        self._prime(self.http, ())
        print("[init] LLM ready")

    def prime_history(self, history: tuple[tuple[str, str], ...]) -> None:
        """Warm the local prompt cache asynchronously during recording or ASR."""
        if not self._local or not self._prefill_lock.acquire(blocking=False):
            return

        def worker() -> None:
            try:
                with requests.Session() as http:
                    self._prime(http, history)
            except requests.RequestException as exc:
                print(f"[warning] LLM cache warmup failed: {exc}")
            finally:
                self._prefill_lock.release()

        threading.Thread(target=worker, daemon=True).start()

    def stream_chat(
        self,
        history: Sequence[tuple[str, str]],
        question: str,
        cancel_event: threading.Event,
        timings: dict[str, float] | None = None,
    ) -> Iterator[str]:
        """Stream assistant token deltas given conversation history and a question."""
        payload = {
            "model": self.cfg.model,
            "messages": self._messages(history, question),
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
            "top_k": self.cfg.top_k,
            "top_p": self.cfg.top_p,
            "min_p": self.cfg.min_p,
            "repeat_penalty": self.cfg.repeat_penalty,
            "stream": True,
        }

        with self.http.post(
            self.cfg.url, json=payload, stream=True, timeout=self.cfg.timeout_s,
            allow_redirects=not self.profile_context,
        ) as resp:
            resp.raise_for_status()
            if self.profile_context and resp.is_redirect:
                raise RuntimeError("Refusing to redirect a request containing your profile")
            for raw_line in resp.iter_lines():
                if cancel_event.is_set():
                    break
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                event = json.loads(data)
                stats = event.get("timings")
                if timings is not None and isinstance(stats, dict):
                    for key in ("cache_n", "prompt_n", "prompt_ms", "predicted_per_second"):
                        if isinstance(stats.get(key), (int, float)):
                            timings[key] = stats[key]
                choices = event.get("choices")
                if not choices:
                    continue
                content = choices[0].get("delta", {}).get("content")
                if content:
                    yield content
