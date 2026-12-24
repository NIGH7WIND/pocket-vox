"""Concurrent startup and process ownership checks without real servers."""

import threading
import unittest
from unittest.mock import Mock, patch

from pocket_vox.app import initialize, main
from pocket_vox.config import AppConfig
from pocket_vox.services import ServerManager, ServiceStartupError


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AppConfig()
        self.services = ServerManager(self.cfg)
        self.http = Mock()
        self.asr, self.llm, self.tts = [
            self.enterContext(patch("pocket_vox.app." + name))
            for name in ("ASRClient", "LLMClient", "KokoroTTS")
        ]

    def test_all_paths_overlap_and_warm_independently(self):
        entered = threading.Barrier(3, timeout=3)
        warmed = threading.Event()

        def ensure_asr():
            entered.wait()
            self.assertTrue(warmed.wait(3))

        def ensure_llm():
            entered.wait()

        def load_tts(cfg):
            entered.wait()
            self.assertTrue(warmed.wait(3))
            return self.tts.return_value

        self.services.ensure_asr = ensure_asr
        self.services.ensure_llm = ensure_llm
        self.tts.side_effect = load_tts
        self.llm.return_value.warmup.side_effect = warmed.set
        clients = initialize(self.cfg, self.services, self.http)
        self.assertEqual(clients, tuple(m.return_value for m in (self.asr, self.llm, self.tts)))
        for client in clients:
            client.warmup.assert_called_once()

    @patch("pocket_vox.services.subprocess.Popen")
    @patch("pocket_vox.services._resolve_executable", return_value="nemo-speech")
    def test_failure_cancels_readiness_and_blocks_late_spawn(self, resolve, spawn):
        launched = threading.Event()
        spawn.return_value.poll.return_value = None

        def port_open(host, port):
            if port == 8080:
                return True  # pre-existing LLM
            if spawn.called:
                launched.set()
            return False

        def fail():
            self.assertTrue(launched.wait(3))
            raise RuntimeError("GPU unavailable")

        self.tts.return_value.warmup.side_effect = fail
        with patch("pocket_vox.services._is_port_open", side_effect=port_open):
            with self.assertRaisesRegex(ServiceStartupError, "Kokoro.*GPU unavailable"):
                initialize(self.cfg, self.services, self.http)
            self.services.stop()
            with self.assertRaises(ServiceStartupError):
                self.services.ensure_asr()
        spawn.assert_called_once()
        spawn.return_value.terminate.assert_called_once()
        spawn.return_value.wait.assert_called_once()
        self.asr.assert_not_called()

    @patch("pocket_vox.app.SpotlightHUD")
    @patch("pocket_vox.app.requests.Session")
    @patch("pocket_vox.services._is_port_open", return_value=True)
    @patch("pocket_vox.services.subprocess.Popen")
    def test_failed_warmup_closes_http_and_skips_hud(self, spawn, port, session, hud):
        self.llm.return_value.warmup.side_effect = RuntimeError("model unavailable")
        with patch("pocket_vox.app.load_config", return_value=self.cfg):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 1)
        session.return_value.close.assert_called_once()
        spawn.assert_not_called()
        hud.assert_not_called()
