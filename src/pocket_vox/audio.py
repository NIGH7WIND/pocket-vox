"""Audio recording, interruptible playback, and feedback beeps."""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass

from collections.abc import Callable

import numpy as np
import sounddevice as sd


def beep(freq: int, duration_ms: int, enabled: bool = True) -> None:
    """Play a short non-blocking feedback beep on Windows when enabled."""
    if not enabled:
        return
    try:
        import winsound

        threading.Thread(
            target=winsound.Beep, args=(freq, duration_ms), daemon=True
        ).start()
    except Exception:
        pass


class PlaybackProgress:
    """One turn, with one ordered text producer and one playback callback."""

    def __init__(self, question: str) -> None:
        self.question = question
        self.chunks: list[str] = []
        self.starts: list[float] = []
        self.ends: list[float] = []

    def interrupted_turn(self, when: float) -> tuple[str, str]:
        # Snapshot before filtering. The callback may be finishing another block.
        count = sum(end <= when for end in self.ends.copy())
        return self.question, " ".join([*self.chunks[:count], "[Interrupted]"])

    def interrupted_log(self, when: float) -> str:
        """Show the full text of a cut-off chunk separately from completed speech."""
        done = sum(end <= when for end in self.ends.copy())
        lines = ["Bot: " + " ".join([*self.chunks[:done], "[Interrupted]"])]
        if done < len(self.starts) and self.starts[done] <= when:
            lines.append(f"[Cut-off phrase, full text] {self.chunks[done]}")
        return "\n".join(lines)


class AudioMeter:
    """Callbacks publish existing buffers. Only the UI computes amplitude."""

    def __init__(self) -> None:
        self.mic = b""
        self.output: np.ndarray | None = None

    def level(self, mode: str) -> float:
        if mode == "REC" and self.mic:
            samples = np.frombuffer(self.mic, dtype=np.int16)
            scale = 32768.0
        elif mode == "SPEAKING" and self.output is not None:
            samples = self.output
            scale = 1.0
        else:
            return 0.0
        if samples is None or not samples.size:
            return 0.0
        # Sample at most 128 values and convert before squaring PCM16.
        values = samples[::(samples.size + 127) // 128].astype(np.float32, copy=False)
        rms = (float(values @ values) / values.size) ** 0.5 / scale
        return min(1.0, max(0.0, (rms - 0.003) * 6.0) ** 0.6)


def _output_latency() -> float | str:
    """Use a shorter buffer for Windows MME, retaining faster native defaults."""
    if sys.platform == "win32":
        device = sd.query_devices(kind="output")
        if sd.query_hostapis(device["hostapi"])["name"] == "MME":
            return min(0.030, device["default_low_output_latency"])
    return "low"


@dataclass(frozen=True, slots=True)
class Pause:
    frames: int


def play_response(
    audio_q: queue.Queue[tuple[np.ndarray, int] | Pause | None],
    cancel: threading.Event,
    on_start: Callable[[float], None],
    meter: AudioMeter | None = None,
    progress: PlaybackProgress | None = None,
    rate: int | None = None,
) -> None:
    """Keep one mono output stream open across all chunks of a response."""
    if cancel.is_set():
        return
    offset = 0
    pause = idle = 0
    started = False
    finished = threading.Event()
    errors: list[Exception] = []

    def callback(out, frames, timing, _status):
        nonlocal samples, offset, started, pause, idle
        out.fill(0)
        if cancel.is_set():
            raise sd.CallbackAbort
        pos = 0
        block_start = None
        try:
            while pos < frames:
                if pause:
                    count = min(pause, frames - pos)
                    pause -= count
                    pos += count
                    if meter is not None:
                        meter.output = None
                    continue
                if offset == len(samples):
                    try:
                        item = audio_q.get_nowait()
                    except queue.Empty:
                        idle += frames - pos
                        if meter is not None and not pos:
                            meter.output = None
                        return
                    if item is None:
                        raise sd.CallbackStop
                    if isinstance(item, Pause):
                        pause = max(0, item.frames - idle)
                        continue
                    idle = 0
                    samples, sr = item
                    if sr != rate:
                        raise ValueError("TTS sample rate changed during playback")
                    offset = 0
                    continue
                count = min(frames - pos, len(samples) - offset)
                ends_chunk = progress is not None and offset + count == len(samples)
                starts_chunk = progress is not None and offset == 0
                if block_start is None and (not started or starts_chunk or ends_chunk):
                    delay = max(0.0, timing.outputBufferDacTime - timing.currentTime)
                    block_start = time.perf_counter() + delay
                if starts_chunk and len(progress.starts) < len(progress.chunks):
                    progress.starts.append(block_start + pos / rate)
                if not started:
                    on_start(block_start)
                    started = True
                out[pos:pos + count, 0] = samples[offset:offset + count]
                if meter is not None:
                    meter.output = samples[offset:offset + count]
                pos += count
                offset += count
                if ends_chunk:
                    if len(progress.ends) < len(progress.chunks):  # exclude final silence
                        progress.ends.append(block_start + pos / rate)
        except sd.CallbackStop:
            raise
        except Exception as exc:
            errors.append(exc)
            raise sd.CallbackAbort from exc

    def open_stream(sample_rate):
        return sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32", latency=_output_latency(),
            callback=callback, finished_callback=finished.set,
        )

    # Warmup provides the rate, so device setup can overlap generation.
    # Start callbacks only once the first audio is available.
    stream = open_stream(rate) if rate is not None else None
    try:
        first = audio_q.get()
        if first is None or cancel.is_set():
            return
        samples, actual_rate = first
        if stream is None or actual_rate != rate:
            if stream is not None:
                stream.close()
                stream = None
            rate = actual_rate
            stream = open_stream(rate)
        stream.start()
        finished.wait()
        if errors:
            raise errors[0]
    finally:
        if meter is not None:
            meter.output = None
        if stream is not None:
            stream.close()


class AudioRecorder:
    """Thread-safe microphone recorder backed by sounddevice.InputStream."""

    def __init__(self, sample_rate: int, channels: int) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._sample_count = 0
        self._on_chunk: Callable[[bytes], None] | None = None
        self._stream: sd.InputStream | None = None

    def _callback(self, indata, frame_count, _time_info, _status) -> None:
        self._sample_count += frame_count
        if self._on_chunk is not None:
            self._on_chunk(indata.tobytes())

    def start(self, on_chunk: Callable[[bytes], None] | None = None) -> None:
        """Start capturing microphone audio, optionally streaming raw PCM16 chunks."""
        self._sample_count = 0
        self._on_chunk = on_chunk
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> int:
        """Wait for the last callback and return the number of captured frames."""
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        self._on_chunk = None
        count, self._sample_count = self._sample_count, 0
        return count
