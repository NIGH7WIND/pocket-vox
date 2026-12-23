"""Unit tests for configuration loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pocket_vox.config import load_config


class TestConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                cfg = load_config()
            finally:
                os.chdir(old_cwd)

        self.assertEqual(cfg.asr.url, "http://127.0.0.1:8001")
        self.assertEqual(cfg.tts.model_path, Path("models/kokoro-v1.0.onnx"))
        self.assertEqual(cfg.tts.device, "auto")
        self.assertEqual(cfg.audio.sample_rate, 16000)
        self.assertEqual(cfg.assistant.toggle_key, "caps_lock")

    def test_precedence_toml_then_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            toml_file = tmp_path / "config.toml"
            toml_file.write_text(
                '[tts]\nvoice = "toml_voice"\nspeed = 1.5\ndevice = "cpu"\n'
                "[audio]\nbeep_enabled = false\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"KOKORO_VOICE": "env_voice", "BEEP_ENABLED": "true"},
                clear=False,
            ):
                cfg = load_config(config_path=toml_file)

        self.assertEqual(cfg.tts.voice, "env_voice")
        self.assertEqual(cfg.tts.speed, 1.5)
        self.assertEqual(cfg.tts.device, "cpu")
        self.assertTrue(cfg.audio.beep_enabled)


if __name__ == "__main__":
    unittest.main()
