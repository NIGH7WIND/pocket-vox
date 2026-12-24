"""Unit tests for configuration loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pocket_vox.config import LLMConfig, ProfileConfig, load_config
from pocket_vox.providers import LLMClient


class TestConfig(unittest.TestCase):
    def test_profile_and_prompt_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('[llm]\nsystem_prompt = "Custom"\n[profile]\nenabled = true\nhardware = "Laptop"')
            with patch.dict(os.environ, {}, clear=True):
                cfg = load_config(path)
            client = LLMClient(cfg.llm, None, cfg.profile)
            self.assertTrue(client.system_prompt.startswith("Custom"))
            self.assertIn("Laptop", client.system_prompt)
            self.assertNotIn("Background", client.system_prompt)

    def test_disabled_or_remote_profile_omitted(self):
        profile = ProfileConfig(hardware="Private")
        cfg = LLMConfig()
        self.assertEqual(LLMClient(cfg, None, profile).system_prompt, cfg.system_prompt)
        profile.enabled = True
        cfg.url = "https://example.com/chat"
        self.assertEqual(LLMClient(cfg, None, profile).system_prompt, cfg.system_prompt)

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
