# Gemma scheduling and spoken phrasing

All tests used the configured Gemma E2B, 4096 context, Q8 K/V, one server
slot, 512/256 batches, CPU NeMo and CUDA Kokoro at 1.15x. No driver or system
power settings were changed. The current prompt includes the user's LaTeX
instruction. This is a fresh baseline.

## Scheduling probe

[Isolated results](scheduling.json) from scheduling.py alternate three
seconds of idle time with immediate follow-ups. With 357 cached tokens and
15–16 processed, median evaluation took 204.6 ms after idle versus 55.5 ms
on immediate follow-ups. Median starting SM clocks were 397 and 1159 MHz.
First token took 223 and 74 ms respectively. A one-token local request 180 ms
before the test question gave 159 ms. GPU clocks are sampled, so this shows
an association and does not attribute all overhead to clock changes.

## Full pipeline

Each row used four synthetic questions twice after one warmup. Timings in
milliseconds are medians from the last input block before ASR commit to
estimated DAC, excluding mic stop, and from the actual chat request to its
first token. Memory is sampled peak summed working set, private commit and
device-wide VRAM in MiB. See [measurement method](README.md). Rows are
separate processes. Timing noise and wording changes affect comparisons.

| Run | DAC | First token | ASR | First synthesis | RAM | Commit | VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](phase3_base.json) | 1037 | 324 | 173 | 330 | 4058 | 9403 | 2223 |
| [Short spoken opening](phase3_spoken.json) | 995 | 294 | 189 | 281 | 4064 | 9412 | 2225 |
| [20-word allowance](phase3_sentence.json) | 1006 | 309 | 185 | 283 | 4057 | 9251 | 2223 |
| [30 ms MME request](phase3_buffer.json) | 926 | 264 | 192 | 293 | 4056 | 9257 | 2225 |
| [Four ASR threads, rejected](phase3_four.json) | 955 | 262 | 199 | 307 | 4060 | 9345 | 2223 |
| [Sentence preference, two threads, no prime](phase3_check.json) | 948 | 314 | 202 | 297 | 4055 | 9305 | 2225 |
| [Same with submit prime](phase3_prime.json) | 789 | 106 | 227 | 293 | 4061 | 9407 | 2225 |
| [Final, 24-word fallback](phase3_final.json) | 828 | 144 | 237 | 301 | 4062 | 9411 | 2225 |

Final range was 727–897 ms. All eight timed turns completed all chunks without
reported buffer underruns or estimated gaps.

The first attempted prime trial was wired to the optional cache test and is
stored as [an additional unprimed control](phase3_control.json). The corrected
trial starts the prime just before sending ASR silence. Compared with the
matching no-prime control, median real prompt evaluation fell from 303 to
71 ms. One additional local inference uses power and could delay submission
on slower devices. The real chat still waits for the final transcript.

The Windows WASAPI experiment failed on worker-thread stream startup and was
discarded. The retained Windows MME device reported ~27 ms DAC delay versus
~86 ms previously. All completed timed runs reported zero underflows.
No actual speakers or microphones were recorded. The benchmark discarded audio
after the real callback. Empty history and greedy decoding improve repeatability.
Long prompts, full history and day-to-day sampling can change these results.

## Prosody

The original ten-word split stranded “mass.” in one trial. The prompt now
asks for a simple opening without losing qualifications. Sentence mode delays
early comma or conjunction cuts. A 20-word fallback still split the rainbow
list in the original text, so the final fallback allows 24 words. Longer
first sentences may take longer to play. The standard timed prompt produced
shorter sentences than either fallback. Use prosody.py for a fixed-text
comparison using the original answers, voice and speed. The WAVs include
half a second between examples. Subjective naturalness needs listening.

Run from the project root with the two local service ports free.

```powershell
.venv\Scripts\python.exe benchmarks/scheduling.py
.venv\Scripts\python.exe benchmarks/phase1.py original.json --old-prompt --words 10 --latency 0.09
.venv\Scripts\python.exe benchmarks/phase1.py unprimed.json
.venv\Scripts\python.exe benchmarks/phase1.py optimized.json --prime
.venv\Scripts\python.exe benchmarks/prosody.py
```
