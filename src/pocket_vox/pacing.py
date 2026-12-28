"""Add breathing room without splitting Kokoro's speech into isolated phrases."""

import re

import numpy as np

from pocket_vox.config import TTSConfig


MARK = re.compile(r"""([.!?,;:…])["'”’)]*(?=\s|$)""")


def target(mark: str, cfg: TTSConfig) -> int:
    return max(0, cfg.sentence_pause_ms if mark in ".!?…" else cfg.clause_pause_ms)


def pace(text: str, samples: np.ndarray, rate: int, cfg: TTSConfig, *, timed: bool):
    """Return audio, leading quiet frames and remaining trailing pause in samples."""
    frame = max(1, rate // 200)  # 5 ms
    n = len(samples) // frame
    if not n:
        return samples, 0, 0
    peaks = np.abs(samples[:n * frame].reshape(n, frame)).max(axis=1)
    quiet = peaks <= peaks.max() * 0.02
    voiced = np.flatnonzero(~quiet)
    if not voiced.size:
        return samples, 0, 0
    head = int(voiced[0]) * frame
    tail = len(samples) - (int(voiced[-1]) + 1) * frame
    marks = list(MARK.finditer(text.rstrip()))
    remaining = 0
    if marks and marks[-1].end() == len(text.rstrip()):
        remaining = max(0, target(marks.pop()[1], cfg) * rate // 1000 - tail)
    if timed or not marks:
        return samples, head, remaining

    # Older exports have no phoneme timestamps. Only extend existing substantial
    # gaps near punctuation. Never cut speech at a predicted character offset.
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    gaps = [(int(a), int(b)) for a, b in edges if a and b < n and b - a >= 16]
    parts = []
    start = 0
    for mark in marks:
        estimate = n * mark.start() / len(text)
        nearby = [(a, b) for a, b in gaps if a * frame > start
                  and abs((a + b) / 2 - estimate) <= min(60, n * 0.12)]
        if len(nearby) != 1:
            continue
        a, b = nearby[0]
        missing = target(mark[1], cfg) * rate // 1000 - (b - a) * frame
        if missing > 0:
            cut = (a + b) // 2 * frame
            parts.extend((samples[start:cut], np.zeros(missing, dtype=samples.dtype)))
            start = cut
    if parts:
        samples = np.concatenate([*parts, samples[start:]])
    return samples, head, remaining
