"""Composition root: config loading, service startup, warmup, HUD loop, shutdown."""

from __future__ import annotations

import queue
import sys
import threading

import requests

from pocket_vox.config import load_config
from pocket_vox.controller import VoiceDoubtAssistant
from pocket_vox.hud import SpotlightHUD
from pocket_vox.providers import ASRClient, KokoroTTS, LLMClient
from pocket_vox.services import ServerManager, ServiceStartupError


def main() -> None:
    cfg = load_config()
    services = ServerManager(cfg)

    try:
        services.ensure_running()
    except ServiceStartupError as exc:
        print(f"\n[error] {exc}", file=sys.stderr)
        services.stop()
        raise SystemExit(1) from None

    try:
        print(f"[init] loading Kokoro ({cfg.tts.device})...")
        tts = KokoroTTS(cfg.tts)
        tts.warmup()

        http = requests.Session()
        asr = ASRClient(cfg.asr)
        llm = LLMClient(cfg.llm, http)
        llm.warmup()
        asr.warmup(sample_rate=cfg.audio.sample_rate, channels=cfg.audio.channels)

        ui_queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
        assistant = VoiceDoubtAssistant(
            config=cfg,
            tts=tts,
            asr=asr,
            llm=llm,
            ui_queue=ui_queue,
        )
        hud = SpotlightHUD(ui_queue, on_interrupt=assistant.stop)

        listener_thread = threading.Thread(
            target=assistant.run_listener_loop, daemon=True
        )
        listener_thread.start()

        try:
            hud.run()
        finally:
            assistant.stop()
    finally:
        services.stop()


if __name__ == "__main__":
    main()
