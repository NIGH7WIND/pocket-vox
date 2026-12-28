"""Streaming LLM -> clause chunking -> Kokoro TTS -> interruptible playback pipeline."""

from __future__ import annotations

import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from pocket_vox.audio import AudioMeter, Pause, PlaybackProgress, play_response
from pocket_vox.config import TTSConfig
from pocket_vox.pacing import pace
from pocket_vox.providers import KokoroTTS, LLMClient

CLAUSE_BREAK_RE = re.compile(r"[,;:]\s+")
SENTENCE_BREAK_RE = re.compile(r"""[.!?…]["'”’)]*\s+""")


@dataclass(slots=True)
class TurnMetrics:
    answer: str
    llm_ttft_ms: float
    llm_1st_chunk_ms: float
    llm_total_ms: float
    chunk1_synth_ms: float
    playback_start_ms: float
    chunks: int
    server_timings: dict[str, float]
    submit_to_llm_ms: float
    tts_wait_ms: float
    output_start_ms: float
    dac_delay_ms: float


def extract_ready_chunks(
    buffer: str,
    emitted_first_chunk: bool,
    min_words: int = 7,
    first_chunk_min_words: int = 4,
    first_chunk_max_words: int = 10,
    prefer_sentences: bool = False,
) -> tuple[list[str], str, bool]:
    """Split buffered LLM text into TTS-ready sentence or early clause chunks."""
    ready: list[str] = []

    while buffer:
        limit = 40 if emitted_first_chunk else max(1, first_chunk_max_words)
        if prefer_sentences and not emitted_first_chunk:
            # Allow a complete thought before resorting to a mid-sentence cut.
            limit = max(24, limit)
        words = list(re.finditer(r"\S+\s+", buffer))
        # Hold short openings until another boundary or the final stream flush.
        minimum = 1 if emitted_first_chunk else min(first_chunk_min_words, limit)
        boundary = next((
            match.end() for match in SENTENCE_BREAK_RE.finditer(buffer)
            if len(buffer[:match.end()].split()) >= minimum
        ), None)
        forced = len(words) >= limit and (boundary is None or boundary > words[limit - 1].end())
        if forced:
            boundary = words[limit - 1].end()
            # Prefer breaking before a conjunction over cutting a phrase in two.
            for i in range(limit - 1, max(limit // 2, min_words, minimum) - 1, -1):
                if words[i].group().strip().lower() in {"and", "but", "because", "which", "while", "so"}:
                    boundary = words[i].start()
                    break
        if not emitted_first_chunk and (not prefer_sentences or forced):
            for clause in CLAUSE_BREAK_RE.finditer(buffer):
                if boundary is not None and clause.end() >= boundary:
                    break
                if len(buffer[:clause.end()].split()) >= max(minimum, min_words):
                    boundary = clause.end()
                    break
        if boundary is None:
            break
        ready.append(buffer[:boundary].strip())
        buffer = buffer[boundary:]
        emitted_first_chunk = True

    return ready, buffer, emitted_first_chunk


class SpeechError(RuntimeError):
    """Speech synthesis or output failed."""


def respond_pipelined(
    tts: KokoroTTS,
    llm: LLMClient,
    history: Sequence[tuple[str, str]],
    question: str,
    t_turn_start: float,
    cancel_event: threading.Event,
    first_sent_clause_min_words: int = 7,
    on_speaking: Callable[[], None] | None = None,
    end_pad_ms: int = 0,
    meter: AudioMeter | None = None,
    progress: PlaybackProgress | None = None,
    synthesis_lock: threading.Lock | None = None,
    first_chunk_min_words: int = 4,
    first_chunk_max_words: int = 10,
    prefer_sentences: bool = False,
) -> TurnMetrics | None:
    """Stream LLM tokens, synthesize chunks with Kokoro, and play them with barge-in."""
    text_q: queue.Queue[str | None] = queue.Queue()
    audio_q: queue.Queue[tuple[np.ndarray, int] | Pause | None] = queue.Queue()

    metrics = {"chunk1_synth_ms": 0.0, "playback_start_ms": 0.0, "chunks": 0}
    server_timings: dict[str, float] = {}
    errors: list[BaseException] = []

    synthesis_lock = synthesis_lock or threading.Lock()

    def tts_worker() -> None:
        first_chunk = True
        pending = 0
        try:
            while not cancel_event.is_set():
                item = text_q.get()
                if item is None:
                    if not first_chunk and not cancel_event.is_set() and end_pad_ms > 0:
                        audio_q.put((np.zeros(sr * end_pad_ms // 1000, dtype=np.float32), sr))
                    break
                if cancel_event.is_set():
                    break
                with synthesis_lock:
                    if cancel_event.is_set():
                        break
                    t0 = time.perf_counter()
                    samples, sr = tts.synthesize(item)
                    ready_at = time.perf_counter()
                if cancel_event.is_set():
                    break
                if not len(samples) or sr <= 0:
                    raise ValueError("Speech synthesis returned invalid audio")
                if isinstance(tts.cfg, TTSConfig):
                    samples, head, remaining = pace(item, samples, sr, tts.cfg, timed=tts.has_timings)
                    if pending > head:
                        audio_q.put(Pause(pending - head))
                    pending = remaining
                synth_ms = (ready_at - t0) * 1000.0
                if first_chunk:
                    metrics["tts_wait_ms"] = (t0 - t_llm_start) * 1000 - first_chunk_ready_ms
                    metrics["audio_ready"] = ready_at
                    metrics["chunk1_synth_ms"] = synth_ms
                metrics["chunks"] += 1
                if progress is not None:
                    progress.chunks.append(item)
                audio_q.put((samples, sr))
                if first_chunk:
                    first_chunk = False
                    audio_ms = len(samples) * 1000 / sr
                    print(
                        f"[tts] Chunk 1: {len(item)} chars | {len(item.split())} words | "
                        f"Audio={audio_ms:.0f}ms | Synth={synth_ms:.0f}ms | RTF={synth_ms / audio_ms:.3f}"
                    )
        except BaseException as exc:
            errors.append(exc)
            cancel_event.set()
        finally:
            audio_q.put(None)

    def playback_started(when: float) -> None:
        callback_at = time.perf_counter()
        metrics["output_start_ms"] = (callback_at - metrics["audio_ready"]) * 1000
        metrics["dac_delay_ms"] = max(0, (when - callback_at) * 1000)
        metrics["playback_start_ms"] = (when - t_turn_start) * 1000.0
        if on_speaking and not cancel_event.is_set():
            on_speaking()

    def player_worker() -> None:
        try:
            play_response(audio_q, cancel_event, playback_started, meter, progress, tts.sample_rate)
        except BaseException as exc:
            errors.append(exc)
            cancel_event.set()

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
        for content in llm.stream_chat(history, question, cancel_event, server_timings):
            now_ms = (time.perf_counter() - t_llm_start) * 1000.0
            if ttft_ms is None:
                ttft_ms = now_ms

            answer_parts.append(content)
            buffer += content

            ready, buffer, emitted_first = extract_ready_chunks(
                buffer, emitted_first, first_sent_clause_min_words,
                first_chunk_min_words, first_chunk_max_words, prefer_sentences,
            )
            for chunk in ready:
                if first_chunk_ready_ms is None:
                    first_chunk_ready_ms = now_ms
                text_q.put(chunk)

        llm_total_ms = (time.perf_counter() - t_llm_start) * 1000.0
        if not cancel_event.is_set():
            tail = buffer.strip()
            if tail:
                if first_chunk_ready_ms is None:
                    first_chunk_ready_ms = (time.perf_counter() - t_llm_start) * 1000.0
                text_q.put(tail)
    except Exception:
        cancel_event.set()
        raise
    finally:
        text_q.put(None)
        t_tts.join()
        t_play.join()

    if errors:
        raise SpeechError(str(errors[0])) from errors[0]

    answer = "".join(answer_parts).strip()
    if not answer:
        return None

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
        server_timings=server_timings,
        submit_to_llm_ms=(t_llm_start - t_turn_start) * 1000,
        tts_wait_ms=metrics.get("tts_wait_ms", 0),
        output_start_ms=metrics.get("output_start_ms", 0),
        dac_delay_ms=metrics.get("dac_delay_ms", 0),
    )
