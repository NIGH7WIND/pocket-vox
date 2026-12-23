"""Unit tests for Kokoro asset auto-download and realtime WebSocket ASR."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pocket_vox.providers import (
    RealtimeASRSession,
    _build_realtime_ws_url,
    ensure_kokoro_asset,
)


class TestKokoroAssetDownload(unittest.TestCase):
    def test_skips_when_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "kokoro-v1.0.onnx"
            model.write_bytes(b"existing")
            with patch("pocket_vox.providers.requests.get") as mock_get:
                ensure_kokoro_asset(model, "model")
            mock_get.assert_not_called()
            self.assertEqual(model.read_bytes(), b"existing")

    def test_downloads_known_asset_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "models" / "voices-v1.0.bin"
            mock_resp = MagicMock()
            mock_resp.headers = {"content-length": "10"}
            mock_resp.iter_content.return_value = [b"hello", b"world"]
            mock_resp.__enter__.return_value = mock_resp
            mock_resp.__exit__.return_value = False

            with patch("pocket_vox.providers.requests.get", return_value=mock_resp) as mock_get:
                ensure_kokoro_asset(dest, "voices file")

            mock_get.assert_called_once()
            self.assertEqual(dest.read_bytes(), b"helloworld")
            self.assertFalse(dest.with_name("voices-v1.0.bin.part").exists())

    def test_raises_for_unknown_missing_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "custom-model.onnx"
            with self.assertRaises(FileNotFoundError):
                ensure_kokoro_asset(custom, "model")


class TestRealtimeASR(unittest.TestCase):
    def test_build_realtime_ws_url(self) -> None:
        self.assertEqual(
            _build_realtime_ws_url("http://127.0.0.1:8001", "nemotron-3.5"),
            "ws://127.0.0.1:8001/v1/audio/transcriptions/realtime?model=nemotron-3.5",
        )
        self.assertEqual(
            _build_realtime_ws_url("https://asr.example.com/", "nemotron-3.5"),
            "wss://asr.example.com/v1/audio/transcriptions/realtime?model=nemotron-3.5",
        )

    def test_session_streams_chunks_and_commits(self) -> None:
        sent_messages: list[bytes | str] = []
        fake_ws = MagicMock()
        fake_ws.send.side_effect = lambda msg: sent_messages.append(msg)
        fake_ws.__iter__.return_value = iter(
            [
                json.dumps({"type": "session.created"}),
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.delta",
                        "delta": "hello ",
                    }
                ),
                json.dumps(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "transcript": "hello world",
                    }
                ),
            ]
        )
        fake_ws.__enter__.return_value = fake_ws
        fake_ws.__exit__.return_value = False

        with patch("pocket_vox.providers.ws_connect", return_value=fake_ws):
            session = RealtimeASRSession("ws://127.0.0.1:8001/v1/audio/transcriptions/realtime")
            session.send_audio(b"\x01\x02\x03\x04")
            transcript, latency_ms = session.finish()

        self.assertEqual(transcript, "hello world")
        self.assertGreaterEqual(latency_ms, 0.0)
        self.assertEqual(sent_messages[0], b"\x01\x02\x03\x04")
        self.assertEqual(
            json.loads(sent_messages[1]), {"type": "input_audio_buffer.commit"}
        )


class TestKokoroPadding(unittest.TestCase):
    def test_synthesize_appends_trailing_silence(self) -> None:
        from pocket_vox.config import TTSConfig
        from pocket_vox.providers import KokoroTTS
        import numpy as np

        tts = object.__new__(KokoroTTS)
        tts.cfg = TTSConfig(end_pad_ms=200)
        tts._kokoro = MagicMock()
        tts._kokoro.create.return_value = (np.ones(100, dtype=np.float32), 24000)

        audio, sr = tts.synthesize("hi")
        self.assertEqual(sr, 24000)
        expected_pad = int(24000 * 200 / 1000)
        self.assertEqual(len(audio), 100 + expected_pad)
        self.assertTrue(np.all(audio[100:] == 0.0))


if __name__ == "__main__":
    unittest.main()
