"""Unit tests for ServerManager auto-spawning and graceful error handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pocket_vox.config import AppConfig
from pocket_vox.services import ServerManager, ServiceStartupError


class TestServerManager(unittest.TestCase):
    def test_skips_spawn_when_ports_already_open(self) -> None:
        cfg = AppConfig()
        mgr = ServerManager(cfg)
        with (
            patch("pocket_vox.services._is_port_open", return_value=True),
            patch("pocket_vox.services.subprocess.Popen") as mock_popen,
        ):
            mgr.ensure_asr()
            mgr.ensure_llm()
        mock_popen.assert_not_called()

    def test_graceful_error_when_nemo_not_installed(self) -> None:
        cfg = AppConfig()
        mgr = ServerManager(cfg)
        with (
            patch("pocket_vox.services._is_port_open", return_value=False),
            patch("pocket_vox.services._resolve_executable", return_value=None),
        ):
            with self.assertRaises(ServiceStartupError) as ctx:
                mgr.ensure_asr()
        self.assertIn("nemo-speech", str(ctx.exception))
        self.assertIn("not found", str(ctx.exception))

    def test_graceful_error_when_llama_model_missing(self) -> None:
        cfg = AppConfig()
        mgr = ServerManager(cfg)
        with (
            patch("pocket_vox.services._is_port_open", return_value=False),
            patch(
                "pocket_vox.services._resolve_executable",
                return_value="C:/llama/llama-server.exe",
            ),
        ):
            with self.assertRaises(ServiceStartupError) as ctx:
                mgr.ensure_llm()
        self.assertIn("llama_model_path", str(ctx.exception))

    def test_spawns_and_stops_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "model.gguf"
            gguf.write_bytes(b"gguf")
            cfg = AppConfig()
            cfg.services.llama_model_path = str(gguf)
            mgr = ServerManager(cfg)

            fake_proc = MagicMock()
            fake_proc.poll.return_value = None

            with (
                patch(
                    "pocket_vox.services._is_port_open",
                    side_effect=[False, True, False, True],
                ),
                patch(
                    "pocket_vox.services._resolve_executable",
                    side_effect=["nemo-speech", "llama-server"],
                ),
                patch(
                    "pocket_vox.services.subprocess.Popen",
                    return_value=fake_proc,
                ) as mock_popen,
                patch("pocket_vox.services.requests.get") as mock_get,
            ):
                mock_get.return_value.status_code = 200
                mgr.ensure_asr()
                mgr.ensure_llm()

            self.assertEqual(mock_popen.call_count, 2)
            nemo_cmd = mock_popen.call_args_list[0].args[0]
            llama_cmd = mock_popen.call_args_list[1].args[0]
            self.assertEqual(nemo_cmd[:2], ["nemo-speech", "serve"])
            self.assertIn("--ctx-size", llama_cmd)
            self.assertIn("4096", llama_cmd)
            self.assertEqual(llama_cmd[llama_cmd.index("-b") + 1], "512")
            self.assertEqual(llama_cmd[llama_cmd.index("-ub") + 1], "256")

            mgr.stop()
            self.assertEqual(fake_proc.terminate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
