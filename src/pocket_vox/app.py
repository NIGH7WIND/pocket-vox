"""Composition root: config loading, service startup, warmup, HUD loop, shutdown."""

from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack

import requests

from pocket_vox.config import AppConfig, load_config
from pocket_vox.controller import VoiceDoubtAssistant
from pocket_vox.hud import HUDQueue, SpotlightHUD
from pocket_vox.providers import ASRClient, KokoroTTS, LLMClient
from pocket_vox.services import ServerManager, ServiceStartupError


def initialize(
    cfg: AppConfig, services: ServerManager, http: requests.Session
) -> tuple[ASRClient, LLMClient, KokoroTTS]:
    """Warm each client as soon as its own dependencies are ready."""
    def start_asr() -> ASRClient:
        services.ensure_asr()
        services.check_running()
        client = ASRClient(cfg.asr)
        client.warmup(cfg.audio.sample_rate, cfg.audio.channels)
        return client

    def start_llm() -> LLMClient:
        services.ensure_llm()
        services.check_running()
        client = LLMClient(cfg.llm, http, cfg.profile)
        client.warmup()
        return client

    def start_tts() -> KokoroTTS:
        print(f"[init] loading Kokoro ({cfg.tts.device})...")
        client = KokoroTTS(cfg.tts)
        cleanup.callback(client.close)
        services.check_running()
        client.warmup()
        return client

    with ExitStack() as cleanup, ThreadPoolExecutor(max_workers=3, thread_name_prefix="startup") as pool:
        try:
            asr = pool.submit(start_asr)
            llm = pool.submit(start_llm)
            tts = pool.submit(start_tts)
            names = {asr: "NeMo Speech", llm: "llama-server", tts: "Kokoro"}
            for task in as_completed(names):
                try:
                    task.result()
                except Exception as exc:
                    raise ServiceStartupError(f"{names[task]} initialization failed: {exc}") from exc
            cleanup.pop_all()  # Ownership transfers to the caller after all warmups succeed.
            return asr.result(), llm.result(), tts.result()
        except BaseException:
            # Stop children before the executor waits for other startup tasks.
            services.stop()
            raise


def main() -> None:
    cfg = load_config()
    services = ServerManager(cfg)
    http = requests.Session()
    tts = None
    try:
        try:
            asr, llm, tts = initialize(cfg, services, http)
        except ServiceStartupError as exc:
            print(f"\n[error] {exc}", file=sys.stderr)
            raise SystemExit(1) from None

        ui_queue = HUDQueue()
        assistant = VoiceDoubtAssistant(
            config=cfg,
            tts=tts,
            asr=asr,
            llm=llm,
            ui_queue=ui_queue,
        )
        try:
            hud = SpotlightHUD(
                ui_queue, on_interrupt=assistant.stop,
                audio_level=lambda mode: assistant.meter.level(mode),
            )
            threading.Thread(target=assistant.run_listener_loop, daemon=True).start()
            hud.run()
        finally:
            assistant.stop()
    finally:
        services.stop()
        http.close()
        if tts is not None:
            tts.close()


if __name__ == "__main__":
    main()
