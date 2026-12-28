"""Render identical text through both chunking policies, without playback."""
import json
import wave
from contextlib import closing
from pathlib import Path

import numpy as np

from pocket_vox.config import load_config
from pocket_vox.pipeline import extract_ready_chunks
from pocket_vox.providers import KokoroTTS


def chunks(text, prefer_sentences):
    buffer = ""
    emitted = False
    for char in text:
        ready, buffer, emitted = extract_ready_chunks(
            buffer + char, emitted, prefer_sentences=prefer_sentences
        )
        yield from ready
    if buffer.strip():
        yield buffer.strip()


root = Path(__file__).parent
rows = json.loads((root / "phase3_base.json").read_text())["rows"]
with closing(KokoroTTS(load_config().tts)) as tts:
    tts.warmup()
    for name, sentence_mode in (("before", False), ("after", True)):
        with wave.open(str(root / f"prosody-{name}.wav"), "wb") as out:
            out.setparams((1, 2, tts.sample_rate, 0, "NONE", "not compressed"))
            for row in rows[1:4]:
                text = " ".join(chunk[0] for chunk in row["audio"])
                parts = list(chunks(text, sentence_mode))
                assert " ".join(parts) == text
                print(name, parts)
                for part in parts:
                    samples, rate = tts.synthesize(part)
                    assert rate == tts.sample_rate and np.isfinite(samples).all()
                    out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
                out.writeframes(bytes(tts.sample_rate))  # Half a second between examples.
