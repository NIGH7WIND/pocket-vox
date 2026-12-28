# Phase 1 measurements

See [Phase 2](PHASE2.md) for updated Kokoro results. The replay script now
uses the current Kokoro implementation for all Phase 1 stages.

Windows, RTX 3060 Laptop 6 GiB, Realtek speakers, CPU NeMo (two threads),
Gemma 4 E2B Q4_K_XL with 4096 context and Q8 K/V, CUDA Kokoro, af_heart at 1.15x.
The baseline used the application at e6359c6. Each row adds one change.

| Run | Median submit to estimated DAC (ms) | Output startup (ms) | Peak working set (MiB) | Peak private commit (MiB) | Peak GPU used (MiB) |
|---|---:|---:|---:|---:|---:|
| [Baseline](baseline.json) | 1139.74 | 52.21 | 4125.51 | 9981.93 | 2919.35 |
| [512 batch, 256 microbatch](batch.json) | 1060.35 | 55.67 | 4076.52 | 9749.62 | 2735.35 |
| [Cache selected voice](voice.json) | 1111.68 | 52.00 | 4077.12 | 9760.12 | 2737.35 |
| [Pre-open output](preopen.json) | 1104.23 | 28.43 | 4080.27 | 9752.96 | 2735.35 |
| [Seven-word cap, trial only](short.json) | 1081.43 | 28.58 | 4087.80 | 9761.71 | 2735.35 |

Keep the ten-word cap. Seven words moved the split on six of eight turns for
a 22.8 ms median difference, with no listening evidence for equivalent prosody.

## Method

Each fresh server pair ran one warmup turn and eight timed turns (four synthetic
questions repeated twice). Audio was synthesized locally and resampled to 16 kHz
PCM16 for streaming in 100 ms blocks. Timing starts at the last block, before
ASR padding and commit. It excludes microphone stop, HUD, beeps and keyboard
handling. PortAudio received silence after each real playback callback. DAC
timing is estimated from the driver. No physical listening test was performed.

Temperature was zero, personal profile disabled, and history empty for the
timed turns. Smaller batches changed the endings of two answers. The first
phrases and sample counts matched across all eight retained comparisons.
Baseline waveforms varied between repeats, so hashes cannot prove equivalence.
No output underflows occurred in the retained runs. The unit test checks exact
PCM delivery across chunk boundaries.

The monitor sampled approximately every 25 ms after initialization, including
the warmup turn. JSON peak and idle arrays list combined process working set,
combined private committed memory and device-wide NVML memory in MiB, in order.
The working set may double-count shared pages. Private commit includes
nonresident allocations. GPU readings include other GPU activity. Small
differences and single-run latency changes can reflect normal variation.

## Prompt cache

After the pre-open run, nine independent six-turn histories tested existing
background priming. Three trials per setting gave median first-token times of
192.15 ms without priming, 71.24 ms with 250 ms lead, and 71.61 ms with 1 s
lead. Processed tokens fell from 321 to 11. Priming moves work into recording
time. This test excludes priming time and does not measure its power cost.

## Repeat

Use the configured local models and free both service ports first. Run from
the project root. The stage switches simulate the earlier settings in the
current code. Use a fresh output filename to preserve the original samples.

```powershell
.venv\Scripts\python.exe benchmarks/phase1.py repeat-base.json --stage baseline
.venv\Scripts\python.exe benchmarks/phase1.py repeat-batch.json --stage batch
.venv\Scripts\python.exe benchmarks/phase1.py repeat-voice.json --stage voice
.venv\Scripts\python.exe benchmarks/phase1.py repeat-final.json --cache
.venv\Scripts\python.exe benchmarks/phase1.py repeat-short.json --words 7
```
