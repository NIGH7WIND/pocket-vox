"""Audio recording, interruptible playback, and feedback beeps."""

from __future__ import annotations

import queue
import threading
import time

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


def play_response(
    audio_q: queue.Queue[tuple[np.ndarray, int] | None],
    cancel: threading.Event,
    on_start: Callable[[float], None],
) -> None:
    """Keep one mono output stream open across all chunks of a response."""
    first = audio_q.get()
    if first is None or cancel.is_set():
        return
    samples, rate = first
    offset = 0
    started = False
    finished = threading.Event()
    errors: list[Exception] = []

    def callback(out, frames, timing, _status):
        nonlocal samples, offset, started
        out.fill(0)
        if cancel.is_set():
            raise sd.CallbackAbort
        pos = 0
        try:
            while pos < frames:
                if offset == len(samples):
                    try:
                        item = audio_q.get_nowait()
                    except queue.Empty:
                        return
                    if item is None:
                        raise sd.CallbackStop
                    samples, sr = item
                    if sr != rate:
                        raise ValueError("TTS sample rate changed during playback")
                    offset = 0
                    continue
                if not started:
                    delay = max(0.0, timing.outputBufferDacTime - timing.currentTime)
                    on_start(time.perf_counter() + delay)
                    started = True
                count = min(frames - pos, len(samples) - offset)
                out[pos:pos + count, 0] = samples[offset:offset + count]
                pos += count
                offset += count
        except sd.CallbackStop:
            raise
        except Exception as exc:
            errors.append(exc)
            raise sd.CallbackAbort from exc

    stream = sd.OutputStream(
        samplerate=rate, channels=1, dtype="float32", latency="low",
        callback=callback, finished_callback=finished.set,
    )
    try:
        stream.start()
        finished.wait()
        if errors:
            raise errors[0]
    finally:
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
