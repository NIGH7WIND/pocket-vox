"""VoiceDoubtAssistant state machine, global hotkey listener, barge-in, and clipboard hook."""

from __future__ import annotations

import ctypes
import queue
import sys
import threading
import time
from collections import deque

import pyperclip
from pynput import keyboard

from pocket_vox.audio import AudioMeter, AudioRecorder, PlaybackProgress, beep
from pocket_vox.config import AppConfig
from pocket_vox.pipeline import SpeechError, respond_pipelined
from pocket_vox.providers import ASRClient, KokoroTTS, LLMClient, RealtimeASRSession


def parse_toggle_key(name: str) -> keyboard.Key | keyboard.KeyCode:
    """Resolve a configured key name (e.g. 'caps_lock', 'f9', 'a') to a pynput key."""
    cleaned = name.strip()
    lower = cleaned.lower()
    if lower in keyboard.Key.__members__:
        return keyboard.Key[lower]
    if len(cleaned) == 1:
        return keyboard.KeyCode.from_char(cleaned)
    raise ValueError(f"Unsupported toggle key: {name!r}")


class VoiceDoubtAssistant:
    """Coordinates push-to-talk recording, barge-in, ASR, LLM+TTS pipeline, and HUD."""

    def __init__(
        self,
        config: AppConfig,
        tts: KokoroTTS,
        asr: ASRClient,
        llm: LLMClient,
        ui_queue: queue.Queue[tuple[str, str | None]],
    ) -> None:
        self.config = config
        self.tts = tts
        self.asr = asr
        self.llm = llm
        self.ui_queue = ui_queue
        self.toggle_key = parse_toggle_key(config.assistant.toggle_key)

        self.meter = AudioMeter()
        self._shifts = set()
        self._toggle_down = False
        self._key_lock = threading.Lock()
        self._speaking = False
        self._with_clipboard = False
        self.lock = threading.Lock()
        self.synthesis_lock = threading.Lock()
        self.recording = False
        self.busy = False
        self.stopped = False
        self.recorder = AudioRecorder(
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
        )
        self.asr_session: RealtimeASRSession | None = None
        self.cancel_event = threading.Event()
        self.progress: PlaybackProgress | None = None
        self.history: deque[tuple[str, str]] = deque(
            maxlen=config.assistant.max_history_turns
        )
        self.stop_event = threading.Event()
        self.listener: keyboard.Listener | None = None

    def _set_hud(self, mode: str, text: str | None = None) -> None:
        self.ui_queue.put(("MODE", mode))
        if text is not None:
            self.ui_queue.put(("STATUS", text))

    def on_press(self, key) -> None:
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self._shifts.add(key)
            return
        if key != self.toggle_key or self.stopped:
            return
        with self._key_lock:
            if self._toggle_down:
                return
            self._toggle_down = True
        pressed_at = time.perf_counter()

        with self.lock:
            if self.stopped:
                return
            if self.recording:
                self.recording = False
                try:
                    stop_start = time.perf_counter()
                    total_samples = self.recorder.stop()
                    mic_stop_ms = (time.perf_counter() - stop_start) * 1000
                except Exception as exc:
                    print(f"[error] Failed to stop microphone: {exc}")
                    self._abort_asr()
                    self._set_hud("ERROR", "Mic failed")
                    return
                asr_session = self.asr_session
                self.busy = True
                cancel_event = self.cancel_event
                with_clipboard = self._with_clipboard
                self._set_hud("ASR", "Transcribing...")
            else:
                if self.busy:
                    self.cancel_event.set()
                    if self.progress is not None:
                        self.history.append(self.progress.interrupted_turn(pressed_at))
                        print(self.progress.interrupted_log(pressed_at))
                        self.progress = None
                    self.busy = False
                    self._abort_asr()
                    if not self._speaking:
                        self._set_hud("IDLE")
                        return
                    self._speaking = False
                self.cancel_event = threading.Event()
                self._with_clipboard = bool(self._shifts) and self.config.assistant.include_clipboard_on_doubt
                try:
                    self.asr_session = self.asr.start_session()
                except Exception as exc:
                    print(f"[error] ASR unavailable: {exc}")
                    self._set_hud("ERROR", "ASR offline")
                    return
                try:
                    meter = self.meter = AudioMeter()
                    send = self.asr_session.send_audio

                    def record(chunk: bytes) -> None:
                        meter.mic = chunk
                        send(chunk)

                    self.recorder.start(on_chunk=record)
                except Exception as exc:
                    self._abort_asr()
                    self._set_hud("ERROR", "Mic failed")
                    print(f"[error] Microphone unavailable: {exc}")
                    return
                self.recording = True
                beep(880, 70, enabled=self.config.audio.beep_enabled)
                self._set_hud("REC_CLIPBOARD" if self._with_clipboard else "REC")
                # Once the deque rolls over, the cached first turn no longer matches.
                if self.history and len(self.history) == self.history.maxlen:
                    self.llm.prime_history(tuple(self.history))
                return

        beep(580, 70, enabled=self.config.audio.beep_enabled)
        threading.Thread(
            target=self._process_turn,
            args=(total_samples, asr_session, cancel_event, pressed_at, with_clipboard),
            kwargs={"mic_stop_ms": mic_stop_ms},
            daemon=True,
        ).start()

    def _abort_asr(self) -> None:
        session, self.asr_session = self.asr_session, None
        if session is not None:
            threading.Thread(target=session.abort, daemon=True).start()

    def on_release(self, key) -> None:
        self._shifts.discard(key)
        if key == self.toggle_key:
            with self._key_lock:
                self._toggle_down = False

    def _check_release(self, vk, get_key_state) -> None:
        # A missed key-up must not suppress the next press. Only the high
        # bit indicates physical key-down, regardless of Caps Lock state.
        with self._key_lock:
            if self._toggle_down and not (get_key_state(vk) & 0x8000):
                self._toggle_down = False

    def _build_question(self, transcript: str, with_clipboard: bool) -> str:
        if not with_clipboard:
            return transcript
        try:
            clip = pyperclip.paste().strip()
            if clip and len(clip) <= self.config.assistant.clipboard_max_chars:
                return f"Context from clipboard:\n{clip}\n\nQuestion: {transcript}"
        except Exception:
            pass
        return transcript

    def _process_turn(
        self,
        total_samples: int,
        asr_session: RealtimeASRSession | None,
        cancel_event: threading.Event,
        t_turn_start: float,
        with_clipboard: bool,
        mic_stop_ms: float = 0.0,
    ) -> None:
        # Every recording gets a unique event. Only its owner may publish state.
        def current() -> bool:
            return self.cancel_event is cancel_event and self.busy and not self.stopped

        def speaking() -> None:
            with self.lock:
                if current() and not cancel_event.is_set():
                    self._speaking = True
                    self._set_hud("SPEAKING")

        error = None
        stage = "ASR"
        try:
            if cancel_event.is_set():
                return
            minimum = self.config.audio.sample_rate * self.config.audio.min_record_seconds
            if not total_samples or total_samples < minimum or asr_session is None:
                error = "Too short" if total_samples else "No audio"
                return

            # Overlap the local GPU wake-up with final transcription. The
            # client skips remote endpoints and coalesces in-flight primes.
            with self.lock:
                if not current():
                    return
                history = tuple(self.history)
            self.llm.prime_history(history)

            # Queue PCM16 silence after the last mic chunk, without waiting in real time.
            audio = self.config.audio
            pad_frames = audio.sample_rate * self.config.asr.end_pad_ms // 1000
            if pad_frames > 0:
                asr_session.send_audio(bytes(pad_frames * audio.channels * 2))
            transcript, asr_ms = asr_session.finish()
            with self.lock:
                if not current():
                    return
                self.asr_session = None
                if not transcript:
                    error = "No speech"
                    return
                progress = self.progress = PlaybackProgress(transcript)
                meter = self.meter
                self._set_hud("THINKING", "Thinking...")
                print(f"You: {transcript}")

            stage = "LLM"
            question = self._build_question(transcript, with_clipboard)
            if cancel_event.is_set():
                return
            res = respond_pipelined(
                tts=self.tts,
                llm=self.llm,
                history=history,
                question=question,
                t_turn_start=t_turn_start,
                cancel_event=cancel_event,
                first_sent_clause_min_words=self.config.assistant.first_sent_clause_min_words,
                first_chunk_min_words=self.config.assistant.first_chunk_min_words,
                first_chunk_max_words=self.config.assistant.first_chunk_max_words,
                prefer_sentences=self.config.assistant.prefer_sentences,
                on_speaking=speaking,
                end_pad_ms=self.config.tts.end_pad_ms,
                meter=meter,
                progress=progress,
                synthesis_lock=self.synthesis_lock,
            )
            with self.lock:
                if not current() or cancel_event.is_set():
                    return
                if res is None:
                    error = "No answer"
                    return
                self.progress = None
                self.history.append((transcript, res.answer))
            print(f"Bot: {res.answer}")
            print(
                f"[latency] ASR finish={asr_ms:.0f}ms | LLM TTFT={res.llm_ttft_ms:.0f}ms | "
                f"LLM 1st-chunk={res.llm_1st_chunk_ms:.0f}ms | "
                f"LLM total={res.llm_total_ms:.0f}ms | "
                f"TTS chunk1={res.chunk1_synth_ms:.0f}ms | "
                f"Submit to estimated DAC={res.playback_start_ms:.0f}ms "
                f"({res.chunks} chunks)"
            )
            print(
                f"[stages] Mic stop={mic_stop_ms:.0f}ms | ASR pad={self.config.asr.end_pad_ms}ms audio | "
                f"Other pre-LLM={res.submit_to_llm_ms - mic_stop_ms - asr_ms:.0f}ms | "
                f"TTS wait={res.tts_wait_ms:.0f}ms | Output startup={res.output_start_ms:.0f}ms | "
                f"Estimated DAC delay={res.dac_delay_ms:.0f}ms"
            )
            stats = res.server_timings
            if stats:
                fields = [
                    f"{label}={stats[key]:.0f}{unit}"
                    for key, label, unit in (
                        ("cache_n", "Cached tokens", ""),
                        ("prompt_n", "Processed tokens", ""),
                        ("prompt_ms", "Prompt eval", "ms"),
                        ("predicted_per_second", "Generation", " tok/s"),
                    ) if key in stats
                ]
                print("[llm] " + " | ".join(fields))
        except SpeechError as exc:
            print(f"[error] Speech: {exc}")
            error = "Audio failed"
        except Exception as exc:
            print(f"[error] {stage}: {exc}")
            error = f"{stage} failed"
        finally:
            with self.lock:
                if current():
                    self._speaking = False
                    self.progress = None
                    self.busy = False
                    self._abort_asr()
                    if error:
                        self._set_hud("ERROR", error)
                    else:
                        self._set_hud("IDLE")

    def run_listener_loop(self) -> None:
        print(
            f"\n=== Toggle PTT Ready: press {self.toggle_key} anywhere "
            "(Ctrl+C in console to quit) ==="
        )
        with keyboard.Listener(
            on_press=self.on_press, on_release=self.on_release
        ) as listener:
            self.listener = listener
            try:
                vk = getattr(getattr(self.toggle_key, "value", self.toggle_key), "vk", None)
                if sys.platform == "win32" and vk is not None:
                    get_key_state = ctypes.windll.user32.GetAsyncKeyState
                    while not self.stop_event.wait(0.05):
                        self._check_release(vk, get_key_state)
                else:
                    self.stop_event.wait()
            finally:
                listener.stop()
                self.listener = None

    def stop(self) -> None:
        with self.lock:
            if self.stopped:
                return
            self.stopped = True
            self.stop_event.set()
            self.cancel_event.set()
            self.recording = False
            self.recorder.stop()
            asr_session = self.asr_session
            self.asr_session = None

        if asr_session is not None:
            asr_session.abort()
        if self.listener is not None:
            try:
                self.listener.stop()
            except Exception:
                pass
        self.ui_queue.put(("QUIT", None))
        print("\n[exit] Bye!")
