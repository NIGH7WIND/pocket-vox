"""Unit tests for Kokoro asset auto-download and realtime WebSocket ASR."""

from __future__ import annotations

import json
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pocket_vox.config import ASRConfig, LLMConfig
from pocket_vox.providers import (
    ASRClient,
    LLMClient,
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

    def test_transcript_ready_before_socket_close(self) -> None:
        committed = threading.Event()
        release_close = threading.Event()
        ws = MagicMock()
        ws.__enter__.return_value = ws
        ws.send.side_effect = lambda data: committed.set()
        ws.__exit__.side_effect = lambda *args: release_close.wait(3)

        def messages():
            if committed.wait(1):
                yield json.dumps({"type": "transcription.completed", "text": "ready"})

        ws.__iter__.return_value = messages()
        with patch("pocket_vox.providers.ws_connect", return_value=ws):
            session = RealtimeASRSession("ws://localhost", timeout_s=2)
            result = []
            caller = threading.Thread(target=lambda: result.append(session.finish()[0]))
            caller.start()
            try:
                caller.join(1)
                self.assertEqual(result, ["ready"])
                self.assertTrue(session._worker.is_alive())
            finally:
                release_close.set()
                session._worker.join(2)
                caller.join(2)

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
            session = ASRClient(ASRConfig()).start_session()
            session.send_audio(b"\x01\x02\x03\x04")
            transcript, latency_ms = session.finish()
            session._worker.join(timeout=2)  # inspect sends after background cleanup

        self.assertEqual(transcript, "hello world")
        self.assertGreaterEqual(latency_ms, 0.0)
        self.assertEqual(
            json.loads(sent_messages[0]), {"type": "session.update", "session": {"language": "en-US"}}
        )
        self.assertEqual(sent_messages[1], b"\x01\x02\x03\x04")
        self.assertEqual(
            json.loads(sent_messages[2]), {"type": "input_audio_buffer.commit"}
        )


class TestPromptCache(unittest.TestCase):
    def test_stream_collects_server_stats_without_extra_text(self):
        http = MagicMock()
        response = http.post.return_value.__enter__.return_value
        response.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}',
            b'data: {"choices":[],"timings":{"cache_n":0,"prompt_n":42,"prompt_ms":80,"predicted_per_second":99}}',
            b'data: [DONE]',
        ]
        stats = {}
        client = LLMClient(LLMConfig(), http)
        self.assertEqual(list(client.stream_chat([], "hi", threading.Event(), stats)), ["Hello"])
        self.assertEqual(stats, dict(cache_n=0, prompt_n=42, prompt_ms=80, predicted_per_second=99))

    def test_warmup_and_history_share_chat_prefix(self):
        http = MagicMock()
        client = LLMClient(LLMConfig(), http)
        client.warmup()
        warm = http.post.call_args.kwargs["json"]
        self.assertEqual(warm["messages"][0]["content"], client.system_prompt)
        history = (("question", "answer"),)
        client._prime(http, history)
        prime = http.post.call_args.kwargs["json"]
        self.assertEqual(prime["max_tokens"], 1)
        list(client.stream_chat(history, "next", threading.Event()))
        chat = http.post.call_args.kwargs["json"]
        self.assertEqual(prime["messages"][:-1], chat["messages"][:-1])
        self.assertEqual(chat["messages"][-1]["content"], "next")

    @patch("pocket_vox.providers.threading.Thread")
    def test_remote_history_is_not_prefetched(self, thread):
        client = LLMClient(LLMConfig(url="https://example.com"), MagicMock())
        client.prime_history((("question", "answer"),))
        thread.assert_not_called()


class TestKokoroPadding(unittest.TestCase):
    def test_cuda_reuses_warmup_worker_and_disables_memory_patterns(self):
        import numpy as np
        from pocket_vox.config import TTSConfig
        from pocket_vox.providers import KokoroTTS

        with (
            patch("pocket_vox.providers.ensure_kokoro_asset"),
            patch("pocket_vox.providers.register_nvidia_dlls"),
            patch("pocket_vox.providers.ort.get_available_providers", return_value=["CUDAExecutionProvider"]),
            patch("pocket_vox.providers.ort.InferenceSession") as session,
            patch("pocket_vox.providers.Kokoro.from_session") as create,
        ):
            session.return_value.get_providers.return_value = ["CUDAExecutionProvider"]
            workers = []

            def run(*args, **kwargs):
                workers.append(threading.current_thread())
                return np.ones(10, dtype=np.float32), 24000

            create.return_value.create.side_effect = run
            tts = KokoroTTS(TTSConfig(device="cuda"))
            self.addCleanup(tts.close)
            self.assertFalse(session.call_args.kwargs["sess_options"].enable_mem_pattern)
            tts.warmup()
            tts.synthesize("First turn")
            tts.synthesize("Second turn")
            self.assertEqual(len(workers), 3)
            self.assertEqual(len(set(workers)), 1)
            self.assertIsNot(workers[0], threading.current_thread())
            tts.close()
            self.assertFalse(workers[0].is_alive())

    def test_cpu_keeps_runtime_defaults_and_inline_execution(self):
        from pocket_vox.config import TTSConfig
        from pocket_vox.providers import KokoroTTS

        with (
            patch("pocket_vox.providers.ensure_kokoro_asset"),
            patch("pocket_vox.providers.ort.InferenceSession") as session,
            patch("pocket_vox.providers.Kokoro.from_session"),
        ):
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            tts = KokoroTTS(TTSConfig(device="cpu"))
            self.assertTrue(session.call_args.kwargs["sess_options"].enable_mem_pattern)
            self.assertIsNone(tts._worker)
            tts.close()

    def test_synthesize_leaves_padding_to_pipeline(self) -> None:
        from pocket_vox.config import TTSConfig
        from pocket_vox.providers import KokoroTTS
        import numpy as np

        tts = object.__new__(KokoroTTS)
        tts.cfg = TTSConfig(end_pad_ms=200)
        tts._kokoro = MagicMock()
        tts._worker = None
        tts._voice = np.zeros((1, 256), dtype=np.float32)
        tts._kokoro.create.return_value = (np.ones(100, dtype=np.float32), 24000)

        audio, sr = tts.synthesize("hi")
        self.assertIs(tts._kokoro.create.call_args.kwargs["voice"], tts._voice)
        self.assertEqual(sr, 24000)
        self.assertEqual(len(audio), 100)


if __name__ == "__main__":
    unittest.main()
