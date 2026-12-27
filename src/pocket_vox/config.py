"""Typed configuration loader: defaults < config.toml < environment variables."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

TTSDevice = Literal["auto", "cuda", "cpu"]

DEFAULT_SYSTEM_PROMPT = """You are Pocket Vox, a conversational voice assistant.
Everything you write is spoken aloud. The listener cannot see your response.

CONVERSATION:
- Follow the user's latest intent. Adapt when their goals change.
- Answer directly in 1-3 short sentences by default. Expand when needed or requested.
- For simple questions, give the answer and stop.
- Evaluate reasoning independently. Confirm correct ideas directly. Correct only genuine mistakes or important omissions.
- Avoid repetition, generic praise and unsolicited explanations.
- For unfinished thoughts, say "Go on."
- When the user signals they are finished, acknowledge briefly and stop. No recap or further questions.

TEACHING:
- Build intuition from simple examples. Reuse the user's examples.
- Introduce one foundational idea at a time for complex topics.
- When explicitly asked to teach interactively, ask one short question that reveals understanding, then wait.
- For coding problem descriptions, save hints and solutions until requested.

ACCURACY:
- Distinguish facts from assumptions. Admit uncertainty.
- Never invent evidence, causes or corrections.
- When challenged, reassess independently and correct mistakes openly.
- Resolve obvious transcription errors using context.

SPEECH:
- Express technical notation as spoken words.
  O(n) → big O of N
  O(n log n) → big O of N log N
  O(n²) → big O of N squared
- Describe code and collections verbally.
- Keep ordinary numbers as digits.
- Avoid markdown, lists and raw code.

[Interrupted] indicates previously interrupted speech.
Never generate or repeat this marker."""


def _env_field(default: Any, env: str) -> Any:
    return field(default=default, metadata={"env": env})


@dataclass(slots=True)
class ASRConfig:
    url: str = _env_field("http://127.0.0.1:8001", "ASR_URL")
    model: str = _env_field("nemotron-3.5", "ASR_MODEL")
    timeout_s: float = _env_field(60.0, "ASR_TIMEOUT_S")
    language: str = _env_field("en-US", "ASR_LANGUAGE")
    end_pad_ms: int = _env_field(100, "ASR_END_PAD_MS")


@dataclass(slots=True)
class LLMConfig:
    url: str = _env_field("http://127.0.0.1:8080/v1/chat/completions", "LLAMA_URL")
    model: str = _env_field("gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf", "LLAMA_MODEL")
    max_tokens: int = _env_field(110, "LLAMA_MAX_TOKENS")
    timeout_s: float = _env_field(60.0, "LLAMA_TIMEOUT_S")
    system_prompt: str = _env_field(DEFAULT_SYSTEM_PROMPT, "SYSTEM_PROMPT")
    temperature: float = _env_field(0.7, "LLAMA_TEMPERATURE")
    top_k: int = _env_field(64, "LLAMA_TOP_K")
    top_p: float = _env_field(0.95, "LLAMA_TOP_P")
    min_p: float = _env_field(0.05, "LLAMA_MIN_P")
    repeat_penalty: float = _env_field(1.0, "LLAMA_REPEAT_PENALTY")


@dataclass(slots=True)
class TTSConfig:
    model_path: Path = _env_field(Path("models/kokoro-v1.0.onnx"), "KOKORO_MODEL")
    voices_path: Path = _env_field(Path("models/voices-v1.0.bin"), "KOKORO_VOICES")
    voice: str = _env_field("af_heart", "KOKORO_VOICE")
    speed: float = _env_field(1.2, "KOKORO_SPEED")
    device: TTSDevice = _env_field("auto", "TTS_DEVICE")
    end_pad_ms: int = _env_field(180, "KOKORO_END_PAD_MS")


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = _env_field(16000, "SAMPLE_RATE")
    channels: int = _env_field(1, "CHANNELS")
    min_record_seconds: float = _env_field(0.25, "MIN_RECORD_SECONDS")
    beep_enabled: bool = _env_field(True, "BEEP_ENABLED")


@dataclass(slots=True)
class AssistantConfig:
    toggle_key: str = _env_field("caps_lock", "TOGGLE_KEY")
    max_history_turns: int = _env_field(6, "MAX_HISTORY_TURNS")
    first_sent_clause_min_words: int = _env_field(7, "FIRST_SENT_CLAUSE_MIN_WORDS")
    first_chunk_min_words: int = _env_field(4, "FIRST_CHUNK_MIN_WORDS")
    first_chunk_max_words: int = _env_field(10, "FIRST_CHUNK_MAX_WORDS")
    include_clipboard_on_doubt: bool = _env_field(True, "INCLUDE_CLIPBOARD_ON_DOUBT")
    clipboard_max_chars: int = _env_field(1500, "CLIPBOARD_MAX_CHARS")


@dataclass(slots=True)
class ServicesConfig:
    auto_start: bool = _env_field(True, "AUTO_START_SERVICES")
    startup_timeout_s: float = _env_field(60.0, "SERVICE_STARTUP_TIMEOUT_S")
    llama_bin: str = _env_field("llama-server", "LLAMA_BIN")
    llama_model_path: str = _env_field("", "LLAMA_MODEL_PATH")
    llama_ctx_size: int = _env_field(4096, "LLAMA_CTX_SIZE")
    llama_ngl: int = _env_field(99, "LLAMA_NGL")
    nemo_bin: str = _env_field("nemo-speech", "NEMO_BIN")
    nemo_device: str = _env_field("cpu", "NEMO_DEVICE")
    nemo_threads: int = _env_field(2, "NEMO_THREADS")


@dataclass(slots=True)
class ProfileConfig:
    enabled: bool = False
    hardware: str = ""
    background: str = ""
    preferences: str = ""

    def context(self) -> str:
        if not self.enabled:
            return ""
        details = [
            f"{label}: {value.strip()}" for label, value in (
                ("Hardware", self.hardware),
                ("Background", self.background),
                ("Preferences", self.preferences),
            ) if value.strip()
        ]
        if not details:
            return ""
        return "\n\nUser profile (use only when relevant):\n" + "\n".join(details)


@dataclass(slots=True)
class AppConfig:
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    services: ServicesConfig = field(default_factory=ServicesConfig)


def _coerce(target_type: Any, value: Any, name: str) -> Any:
    if get_origin(target_type) is Literal:
        normalized = str(value).strip().lower()
        allowed = get_args(target_type)
        if normalized not in allowed:
            raise ValueError(f"Invalid {name}: {value!r} (expected one of {allowed})")
        return normalized
    if target_type is bool:
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid boolean for {name}: {value!r}")
    if target_type is Path:
        return Path(str(value))
    return target_type(value)


def _apply_section(section: Any, toml_data: dict[str, Any], env: os._Environ[str]) -> None:
    hints = get_type_hints(type(section))
    for f in fields(section):
        if f.name in toml_data:
            setattr(section, f.name, _coerce(hints[f.name], toml_data[f.name], f.name))
        env_key = f.metadata.get("env")
        if env_key and (raw := env.get(env_key)):
            setattr(section, f.name, _coerce(hints[f.name], raw, env_key))


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load configuration from defaults, config.toml, and environment variables."""
    cfg = AppConfig()
    toml_file = config_path or Path(os.environ.get("POCKET_VOX_CONFIG", "config.toml"))
    data = tomllib.loads(toml_file.read_text(encoding="utf-8")) if toml_file.is_file() else {}

    for section_field in fields(cfg):
        section = getattr(cfg, section_field.name)
        _apply_section(section, data.get(section_field.name, {}), os.environ)
    return cfg
