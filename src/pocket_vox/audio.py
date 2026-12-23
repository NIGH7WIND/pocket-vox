"""Audio recording, WAV encoding, interruptible playback, and feedback beeps."""

from __future__ import annotations

import io
import threading
import time
import wave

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


def encode_wav(audio: np.ndarray, sample_rate: int, channels: int) -> bytes:
    """Encode a 16-bit PCM numpy array into WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()


def stop_playback() -> None:
    """Immediately stop any active sounddevice playback."""
    sd.stop()


def play_audio_interruptible(
    samples: np.ndarray,
    sample_rate: int,
    cancel_event: threading.Event,
    poll_interval_s: float = 0.03,
) -> None:
    """Play audio samples and abort promptly if cancel_event is set."""
    if cancel_event.is_set():
        return
    sd.play(samples, sample_rate)
    while True:
        stream = sd.get_stream()
        if stream is None or not stream.active:
            break
        if cancel_event.is_set():
            sd.stop()
            break
        time.sleep(poll_interval_s)


class AudioRecorder:
    """Thread-safe microphone recorder backed by sounddevice.InputStream."""

    def __init__(self, sample_rate: int, channels: int) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._frames: list[np.ndarray] = []
        self._on_chunk: Callable[[bytes], None] | None = None
        self._stream: sd.InputStream | None = None
        self._active = False

    def _callback(self, indata, _frame_count, _time_info, _status) -> None:
        if self._active:
            chunk = indata.copy()
            self._frames.append(chunk)
            if self._on_chunk is not None:
                self._on_chunk(chunk.tobytes())

    def start(self, on_chunk: Callable[[bytes], None] | None = None) -> None:
        """Start capturing microphone audio, optionally streaming raw PCM16 chunks."""
        self._frames = []
        self._on_chunk = on_chunk
        self._active = True
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> list[np.ndarray]:
        """Stop capturing and return the recorded frames."""
        self._active = False
        self._on_chunk = None
        stream = self._stream
        self._stream = None
        frames = self._frames
        self._frames = []
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        return frames
