# Pocket Vox

https://github.com/user-attachments/assets/4f3aaa4d-c434-4714-8e04-1e5afad9e557

A **low-latency, 100% local push-to-talk voice assistant** that runs in **~2,400 MiB peak VRAM** and starts speaking in **~1.2 seconds**. Press a global hotkey from any app to ask a question out loud—optionally with your clipboard as context—and hear a streamed spoken response with a minimal floating HUD and instant barge-in.

```mermaid
flowchart LR
    Mic["1. Mic (CapsLock)"] -->|"PCM16 Stream"| ASR["2. Realtime ASR (nemo-speech)"]
    ASR -->|"Transcript"| LLM["3. Streaming LLM (llama-server)"]
    Clip["Clipboard (Optional)"] -->|"Context"| LLM
    LLM -->|"Clause Chunks"| TTS["4. Kokoro TTS (GPU)"]
    TTS -->|"Audio"| Spk["5. Speaker + HUD"]
```

## Features

- **Global Push-to-Talk & Instant Barge-In**: Press `CapsLock` (configurable) from any window to start/stop recording. Press again while the assistant is thinking or speaking to interrupt immediately.
- **Real-Time Streaming ASR**: Streams 16 kHz PCM16 audio over WebSocket (`/v1/audio/transcriptions/realtime`) to `nemo-speech` (`nemotron-3.5`) for low latency and flat VRAM usage on long recordings.
- **Pipelined LLM → TTS → Playback**: Streams tokens from an OpenAI-compatible `/v1/chat/completions` server, splits early clauses/sentences, synthesizes speech on GPU with Kokoro ONNX (`CUDAExecutionProvider` with CPU fallback), and plays audio interruptibly.
- **Zero-Friction Setup**:
  - Automatically downloads Kokoro v1.0 assets (`kokoro-v1.0.onnx` & `voices-v1.0.bin`) into `models/` on first launch.
  - Automatically starts `nemo-speech` and `llama-server` if they aren't already running (or reuses existing instances).
- **Clipboard Context Hook**: Hold Shift when starting a recording to include clipboard text. Ordinary turns never read the clipboard.
- **Floating PySide6 HUD**: Always-on-top, click-through animated pill (`SpotlightHUD`) showing `Listening`, `Transcribing`, `Thinking`, and `Speaking` states.

---

## Quick Start

### 1. Prerequisites

- **Python** `>= 3.12` and [`uv`](https://docs.astral.sh/uv/)
- **ASR Server**: [`nemo-speech`](https://github.com/NVIDIA-NeMo/NeMo-Speech.cpp) installed on `PATH` (or configure `services.nemo_bin`)
- **LLM Server**: `llama-server` from [`llama.cpp`](https://github.com/ggml-org/llama.cpp) + a local `.gguf` model (e.g. `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf`)
- *(Optional)* **CUDA 12** for GPU-accelerated Kokoro TTS (`auto` falls back to CPU if CUDA is unavailable)

### 2. Install

```powershell
uv sync
```

### 3. Configure

Copy the example config:

```powershell
copy config.example.toml config.toml
```

Open `config.toml` and set your `llama-server` binary (if not on `PATH`) and `.gguf` model path under `[services]`:

```toml
[services]
auto_start = true
llama_bin = 'C:\llama-server\llama-server.exe'
llama_model_path = 'E:\models\gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf'
```

> **Windows Tip:** In TOML, use **single quotes** (`'C:\path\to\file'`) or **forward slashes** (`"C:/path/to/file"`) for Windows paths so backslashes aren't treated as escape characters.

*(If you prefer starting `nemo-speech` and `llama-server` yourself, Pocket Vox will detect the open ports and reuse them automatically.)*

### 4. Run

```powershell
uv run app.py
# or
uv run pocket-vox
```

On first launch, Kokoro v1.0 model files (~350 MB total) are downloaded automatically to `models/`.

---

## How to Use

| Action | What Happens |
| --- | --- |
| Press **`CapsLock`** (idle) | Starts recording (`Listening` HUD + high beep) |
| Press **`CapsLock`** (recording) | Commits audio stream, transcribes, and streams spoken answer (`Transcribing` → `Thinking` → `Speaking`) |
| Press **`CapsLock`** (transcribing / thinking) | Cancels the current request and hides the HUD |
| Press **`CapsLock`** (speaking) | Interrupts playback and starts recording immediately |
| **Shift + CapsLock** (idle) | Request clipboard context. Submit normally. The clipboard is read after transcription and skipped if over the configured limit. |
| Press **`Ctrl+C`** in terminal | Gracefully stops the assistant and any auto-started servers |
After interrupting speech, press again to submit the new recording. Errors appear in the HUD for two seconds and clear when you start another recording.

The first speech chunk favors a complete sentence so Kokoro can keep a phrase's pitch and rhythm together. Short openings are grouped until four words (`assistant.first_chunk_min_words`) or generation ends. With `assistant.prefer_sentences = true`, the first chunk can reach 24 words or `assistant.first_chunk_max_words`, whichever is larger. At that limit the chunker looks for a clause or conjunction. Later chunks favor sentences up to 40 words. Set `prefer_sentences = false` to restore early clause splitting after `assistant.first_sent_clause_min_words` and the original first-chunk limit. Playback adds `tts.end_pad_ms` of silence once at the end.

Pocket Vox targets 380 ms of quiet between sentences and 190 ms after commas, semicolons and colons. Adjust `tts.sentence_pause_ms` and `tts.clause_pause_ms` independently. Zero disables added silence for that type of punctuation. Existing quiet time counts toward the target. For models without phoneme timings, punctuation inside a chunk only gets extra time when a nearby quiet gap can be identified. The last chunk still uses only the final response padding.

The built-in prompt favors concrete examples and conversational explanations. Explicit requests to slow down and learn interactively can add a short teaching instruction to the chat request. Recognition questions about coding problems can add a reminder to withhold hints. A custom `llm.system_prompt` disables both reminders.

On valid submit, Pocket Vox starts a one-token local request with the existing history while ASR finishes. This can wake an idle GPU before the real question arrives. It costs additional inference work and is skipped for remote endpoints or an in-flight warmup. Windows MME playback requests at most 30 ms of buffering. Other audio drivers keep their native low-latency setting.

---

## Spoken answers and local profile

The built-in prompt asks for a direct spoken answer, with more detail for complex questions. An explicit `llm.system_prompt` or `SYSTEM_PROMPT` replaces it. Remove an old prompt override to use the new default.

Edit `[profile]` in your local `config.toml` and restart to apply changes. Set `enabled = true` and fill in any of `hardware`, `background`, and `preferences` as short strings. The profile is included in each chat request only for localhost, 127.0.0.1 or ::1. Use a trusted local server, since a local proxy could forward requests. No automatic learning occurs.

If you interrupt after transcription, the next turn retains the question and complete phrases estimated to have finished playback, followed by `[Interrupted]`. A cut-off phrase and queued audio are omitted. This uses the same in-memory history limit as completed turns.

## Configuration Reference

Settings are loaded in order: **`defaults` < `config.toml` < `environment variables`** (point to a custom file via `POCKET_VOX_CONFIG`).

| TOML Key | Env Var | Default | Description |
| --- | --- | --- | --- |
| `asr.url` | `ASR_URL` | `http://127.0.0.1:8001` | ASR server base URL |
| `asr.model` | `ASR_MODEL` | `nemotron-3.5` | ASR model name |
| `asr.end_pad_ms` | `ASR_END_PAD_MS` | `100` | Synthetic silence appended before transcription commit, in milliseconds. Set to 0 to disable. |
| `asr.language` | `ASR_LANGUAGE` | `en-US` | Transcription locale. Use `auto` for detection or an empty string for the server default. |
| `llm.url` | `LLAMA_URL` | `http://127.0.0.1:8080/v1/chat/completions` | Chat completions endpoint |
| `llm.model` | `LLAMA_MODEL` | `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` | Model identifier |
| `tts.model_path` | `KOKORO_MODEL` | `models/kokoro-v1.0.onnx` | Kokoro ONNX model path |
| `tts.voices_path` | `KOKORO_VOICES` | `models/voices-v1.0.bin` | Kokoro voices binary path |
| `tts.voice` | `KOKORO_VOICE` | `af_heart` | Kokoro voice ID |
| `tts.speed` | `KOKORO_SPEED` | `1.2` | Speech speed multiplier |
| `tts.device` | `TTS_DEVICE` | `auto` | `auto`, `cuda`, or `cpu` |
| `audio.beep_enabled` | `BEEP_ENABLED` | `true` | Enable start/stop feedback beeps |
| `assistant.toggle_key` | `TOGGLE_KEY` | `caps_lock` | Global push-to-talk key |
| `assistant.include_clipboard_on_doubt` | `INCLUDE_CLIPBOARD_ON_DOUBT` | `true` | Enable Shift + toggle clipboard shortcut |
| `services.auto_start` | `AUTO_START_SERVICES` | `true` | Auto-start ASR/LLM if not running |
| `services.llama_bin` | `LLAMA_BIN` | `llama-server` | Path or command for `llama-server` |
| `services.llama_model_path` | `LLAMA_MODEL_PATH` | `""` | Path to local `.gguf` model |
| `services.llama_ctx_size` | `LLAMA_CTX_SIZE` | `4096` | Context window for `llama-server` |
| `services.nemo_bin` | `NEMO_BIN` | `nemo-speech` | Path or command for `nemo-speech` |
| `services.nemo_device` | `NEMO_DEVICE` | `cpu` | `cpu`, `cuda`, `auto`, etc. |

---

## Performance & VRAM

With the default setup (`gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf`, Nemotron ASR on CPU, Kokoro TTS on GPU):

- **Peak VRAM usage**: ~2,400 MiB
- **Illustrative console output** (example values, not a benchmark)

```text
[tts] Chunk 1: 40 chars | 8 words | Audio=2000ms | Synth=410ms | RTF=0.205
[latency] ASR finish=180ms | LLM TTFT=230ms | LLM 1st-chunk=350ms | LLM total=820ms | TTS chunk1=410ms | Submit to estimated DAC=1120ms (2 chunks)
[stages] Mic stop=45ms | ASR pad=100ms audio | Other pre-LLM=10ms | TTS wait=5ms | Output startup=95ms | Estimated DAC delay=25ms
[llm] Cached tokens=413 | Processed tokens=32 | Prompt eval=200ms | Generation=96 tok/s
```

The first TTS chunk is logged as soon as it enters the playback queue, including for replies interrupted later. Real-time factor (RTF) divides synthesis time by generated audio duration, excluding queue waits and final silence. Below 1 means synthesis was faster than playback.

ASR padding measures synthetic audio length, not elapsed time. LLM first-chunk time includes TTFT. Output startup runs from the first synthesized audio to the first playback callback. DAC delay estimates the remaining device buffering. The optional LLM line shows server counters when available.

---

## Project Structure & Tests

```text
pocket-vox/
├── app.py                        # Root entrypoint (`uv run app.py`)
├── config.example.toml           # Example TOML configuration
├── pyproject.toml
├── src/pocket_vox/
│   ├── __init__.py               # Package export (`pocket-vox` CLI script)
│   ├── app.py                    # Composition root: service startup, warmup, HUD loop
│   ├── config.py                 # Typed dataclasses & config loader
│   ├── services.py               # Auto-start & health checks for llama-server / nemo-speech
│   ├── audio.py                  # Mic recorder & interruptible playback
│   ├── providers.py              # Realtime WebSocket ASR, streaming LLM, Kokoro TTS
│   ├── pipeline.py               # Clause chunking & LLM -> TTS -> audio pipeline
│   ├── controller.py             # VoiceDoubtAssistant state machine & hotkey listener
│   └── hud.py                    # PySide6 SpotlightHUD overlay
└── tests/
    ├── test_config.py
    ├── test_pipeline.py
    ├── test_providers.py
    └── test_services.py
```

Run the unit test suite:

```powershell
uv run python -m unittest discover -s tests -v
```
