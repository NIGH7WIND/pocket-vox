"""VoiceDoubtAssistant state machine, global hotkey listener, barge-in, and clipboard hook."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np
import pyperclip
from pynput import keyboard

from pocket_vox.audio import AudioRecorder, beep, stop_playback
from pocket_vox.config import AppConfig
from pocket_vox.pipeline import respond_pipelined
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

        self.lock = threading.Lock()
        self.recording = False
        self.busy = False
        self.stopped = False
        self.recorder = AudioRecorder(
            sample_rate=config.audio.sample_rate,
            channels=config.audio.channels,
        )
        self.asr_session: RealtimeASRSession | None = None
        self.cancel_event = threading.Event()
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
        if key != self.toggle_key or self.stopped:
            return

        frames: list[np.ndarray] = []
        asr_session: RealtimeASRSession | None = None
        start_asr = False

        with self.lock:
            if self.recording:
                self.recording = False
                frames = self.recorder.stop()
                asr_session = self.asr_session
                self.asr_session = None
                self.busy = True
                start_asr = True
            elif self.busy:
                print("\n[barge-in] Stopping current response...")
                self.cancel_event.set()
                if self.asr_session is not None:
                    self.asr_session.abort()
                    self.asr_session = None
                stop_playback()
                self._set_hud("IDLE")
                return
            else:
                self.cancel_event = threading.Event()
                self.recording = True
                asr_session = self.asr.start_session()
                self.asr_session = asr_session
                self.recorder.start(on_chunk=asr_session.send_audio)
                beep(880, 70, enabled=self.config.audio.beep_enabled)
                self._set_hud("REC", "Listening")
                print(
                    f"\n[REC] Listening... (press {self.config.assistant.toggle_key} again to send)"
                )
                return

        if start_asr:
            beep(580, 70, enabled=self.config.audio.beep_enabled)
            self._set_hud("ASR", "Transcribing...")
            threading.Thread(
                target=self._process_turn,
                args=(frames, asr_session, self.cancel_event),
                daemon=True,
            ).start()

    def on_release(self, key) -> None:
        return

    def _build_question(self, transcript: str) -> str:
        if not self.config.assistant.include_clipboard_on_doubt:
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
        frames: list[np.ndarray],
        asr_session: RealtimeASRSession | None,
        cancel_event: threading.Event,
    ) -> None:
        try:
            if not frames or asr_session is None or cancel_event.is_set():
                if asr_session is not None:
                    asr_session.abort()
                print("[warn] No audio captured.")
                return

            total_samples = sum(len(f) for f in frames)
            min_samples = int(
                self.config.audio.sample_rate * self.config.audio.min_record_seconds
            )
            if total_samples < min_samples:
                asr_session.abort()
                print("[warn] Clip too short.")
                return

            self._set_hud("ASR", "Transcribing...")
            t_turn_start = time.perf_counter()
            transcript, asr_ms = asr_session.finish()
            if not transcript or cancel_event.is_set():
                print("[warn] Empty transcript.")
                return

            question = self._build_question(transcript)
            print(f"You: {transcript}")
            self._set_hud("THINKING", "Thinking...")

            res = respond_pipelined(
                tts=self.tts,
                llm=self.llm,
                history=self.history,
                question=question,
                t_turn_start=t_turn_start,
                cancel_event=cancel_event,
                first_sent_clause_min_words=self.config.assistant.first_sent_clause_min_words,
                ui_queue=self.ui_queue,
            )
            if res is None or cancel_event.is_set():
                return

            self.history.append((transcript, res.answer))
            print(f"Bot: {res.answer}")
            print(
                f"[latency] ASR={asr_ms:.0f}ms | LLM TTFT={res.llm_ttft_ms:.0f}ms | "
                f"LLM 1st-chunk={res.llm_1st_chunk_ms:.0f}ms | "
                f"TTS chunk1={res.chunk1_synth_ms:.0f}ms | "
                f"E2E playback start={res.playback_start_ms:.0f}ms "
                f"({res.chunks} chunks)"
            )
        except Exception as exc:
            print(f"[error] {exc}")
        finally:
            with self.lock:
                self.busy = False
                still_recording = self.recording
            if not still_recording:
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
                while not self.stop_event.is_set():
                    time.sleep(0.2)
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
        stop_playback()
        if self.listener is not None:
            try:
                self.listener.stop()
            except Exception:
                pass
        self.ui_queue.put(("QUIT", None))
        print("\n[exit] Bye!")
