"""Streaming LLM -> clause chunking -> Kokoro TTS -> interruptible playback pipeline."""

from __future__ import annotations

import queue
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pocket_vox.audio import play_audio_interruptible, stop_playback
from pocket_vox.providers import KokoroTTS, LLMClient

CLAUSE_BREAK_RE = re.compile(r"[,;:]\s+")
SENTENCE_BREAK_RE = re.compile(r"[.!?](?:\s+|$)")


@dataclass(slots=True)
class TurnMetrics:
    answer: str
    llm_ttft_ms: float
    llm_1st_chunk_ms: float
    llm_total_ms: float
    chunk1_synth_ms: float
    playback_start_ms: float
    chunks: int


def extract_ready_chunks(
    buffer: str,
    emitted_first_chunk: bool,
    min_words: int = 14,
) -> tuple[list[str], str, bool]:
    """Split buffered LLM text into TTS-ready sentence or early clause chunks."""
    ready: list[str] = []

    while True:
        match = SENTENCE_BREAK_RE.search(buffer)
        if not match:
            break
        chunk = buffer[: match.end()].strip()
        buffer = buffer[match.end() :]
        if chunk:
            ready.append(chunk)
            emitted_first_chunk = True

    if not emitted_first_chunk and len(buffer.split()) >= min_words:
        match = CLAUSE_BREAK_RE.search(buffer)
        if match:
            chunk = buffer[: match.end()].strip()
            buffer = buffer[match.end() :]
            if chunk:
                ready.append(chunk)
                emitted_first_chunk = True

    return ready, buffer, emitted_first_chunk


def _drain_queue(q: queue.Queue) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except queue.Empty:
            break


def respond_pipelined(
    tts: KokoroTTS,
    llm: LLMClient,
    history: Sequence[tuple[str, str]],
    question: str,
    t_turn_start: float,
    cancel_event: threading.Event,
    first_sent_clause_min_words: int = 14,
    ui_queue: queue.Queue[tuple[str, str | None]] | None = None,
) -> TurnMetrics | None:
    """Stream LLM tokens, synthesize chunks with Kokoro, and play them with barge-in."""
    text_q: queue.Queue[str | None] = queue.Queue()
    audio_q: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()

    metrics = {"chunk1_synth_ms": 0.0, "playback_start_ms": 0.0, "chunks": 0}
    errors: list[BaseException] = []

    def tts_worker() -> None:
        first_chunk = True
        try:
            while not cancel_event.is_set():
                item = text_q.get()
                if item is None or cancel_event.is_set():
                    break
                t0 = time.perf_counter()
                samples, sr = tts.synthesize(item)
                if cancel_event.is_set():
                    break
                synth_ms = (time.perf_counter() - t0) * 1000.0
                if first_chunk:
                    metrics["chunk1_synth_ms"] = synth_ms
                    first_chunk = False
                metrics["chunks"] += 1
                audio_q.put((samples, sr))
        except BaseException as exc:
            errors.append(exc)
        finally:
            _drain_queue(text_q)
            audio_q.put(None)

    def player_worker() -> None:
        first_play = True
        try:
            while not cancel_event.is_set():
                item = audio_q.get()
                if item is None or cancel_event.is_set():
                    break
                samples, sr = item
                if first_play:
                    metrics["playback_start_ms"] = (time.perf_counter() - t_turn_start) * 1000.0
                    first_play = False
                    if ui_queue is not None and not cancel_event.is_set():
                        ui_queue.put(("MODE", "SPEAKING"))
                play_audio_interruptible(samples, sr, cancel_event)
        except BaseException as exc:
            errors.append(exc)
        finally:
            if cancel_event.is_set():
                stop_playback()
            _drain_queue(audio_q)

    t_tts = threading.Thread(target=tts_worker, daemon=True)
    t_play = threading.Thread(target=player_worker, daemon=True)
    t_tts.start()
    t_play.start()

    t_llm_start = time.perf_counter()
    ttft_ms: float | None = None
    first_chunk_ready_ms: float | None = None
    buffer = ""
    emitted_first = False
    answer_parts: list[str] = []

    try:
        for content in llm.stream_chat(history, question, cancel_event):
            now_ms = (time.perf_counter() - t_llm_start) * 1000.0
            if ttft_ms is None:
                ttft_ms = now_ms

            answer_parts.append(content)
            buffer += content

            ready, buffer, emitted_first = extract_ready_chunks(
                buffer, emitted_first, first_sent_clause_min_words
            )
            for chunk in ready:
                if first_chunk_ready_ms is None:
                    first_chunk_ready_ms = now_ms
                text_q.put(chunk)

        if not cancel_event.is_set():
            tail = buffer.strip()
            if tail:
                if first_chunk_ready_ms is None:
                    first_chunk_ready_ms = (time.perf_counter() - t_llm_start) * 1000.0
                text_q.put(tail)
    finally:
        text_q.put(None)
        t_tts.join()
        t_play.join()

    if errors:
        raise errors[0]

    answer = "".join(answer_parts).strip()
    if not answer:
        return None

    llm_total_ms = (time.perf_counter() - t_llm_start) * 1000.0
    return TurnMetrics(
        answer=answer,
        llm_ttft_ms=ttft_ms if ttft_ms is not None else llm_total_ms,
        llm_1st_chunk_ms=(
            first_chunk_ready_ms if first_chunk_ready_ms is not None else llm_total_ms
        ),
        llm_total_ms=llm_total_ms,
        chunk1_synth_ms=metrics["chunk1_synth_ms"],
        playback_start_ms=metrics["playback_start_ms"],
        chunks=int(metrics["chunks"]),
    )
