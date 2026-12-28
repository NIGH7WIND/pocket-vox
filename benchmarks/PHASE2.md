# Kokoro CUDA tuning

## Cause

Replaying the Phase 1 chunks with Kokoro alone reproduced the persistent
512 MiB step on the first boiling-point chunk. The [ONNX Runtime 1.26
trace](arena_excerpt.txt) shows a 16-byte request rounded to 256 bytes.
The CUDA BFC allocator could not satisfy it from available blocks and grew
its arena from 511 to 1023 MiB under the default power-of-two policy.
The 16 bytes triggered growth. They do not describe the size of the live
intermediate tensors. The trace does not identify a specific graph operator.

Disabling session memory patterns prevented the step on the standard replay,
both with and without thread reuse. Switching only the arena growth policy
did little for peak usage. No hard memory cap was added.

## Isolated experiments

Each process replayed the same questions, warmup answer and eight measured
turns from preopen.json, with 14 measured chunks. Times include phonemization
and synthesis. Each row changes one setting from the named parent.
Memory columns are sampled peaks in MiB, with process working set and private
commit from Windows, and whole-device VRAM from NVML. GPU clocks were not
locked. Small latency differences are inconclusive.

| JSON suffix | Parent | Change | Median first ms | RAM | Commit | VRAM |
|---|---|---|---:|---:|---:|---:|
| base | | Phase 1 settings | 510 | 1050 | 2848 | 1307 |
| control | base | unchanged repeat | 511 | 1050 | 2845 | 1305 |
| exact | base | allocate as requested | 501 | 1048 | 2872 | 1291 |
| single | base | reuse one worker after warmup | 280 | 1046 | 2840 | 1305 |
| nopattern | base | disable memory patterns | 547 | 1029 | 2310 | 795 |
| both | nopattern | reuse worker after warmup | 308 | 1029 | 2309 | 793 |
| final | both | include warmup on same thread | 320 | 1022 | 2297 | 789 |
| repeat | final | unchanged repeat | 320 | 1027 | 2300 | 787 |
| threads | base | one intra-op thread | 548 | 1042 | 2837 | 1305 |
| worker | threads | reuse worker after warmup | 302 | 1047 | 2838 | 1303 |
| pattern | worker | disable memory patterns | 305 | 1027 | 2306 | 793 |
| small | worker | limit cuDNN workspace | 322 | 1043 | 2843 | 1311 |
| tight | worker | allocate as requested | 305 | 1030 | 2475 | 949 |
| same | single | include warmup on same thread | 399 | 1047 | 2835 | 1297 |
| fast | same | heuristic convolution search | 617 | 1046 | 2832 | 1297 |
| cpu1 | fast | one intra-op thread | 326 | 1046 | 2832 | 1295 |
| alloc | cpu1 | allocate as requested | 302 | 1034 | 2474 | 941 |

## Full pipeline

Using the [Phase 1 method](README.md), [before](preopen.json) and
[after](phase2_pipeline.json) medians were 437.55 and 371.31 ms for first
synthesis, 1104.23 and 1062.26 ms to estimated DAC. ASR increased from 184.70
to 209.11 ms. Peak working set went from 4080.27 to 4061.04 MiB, private commit
from 9752.96 to 9350.44 MiB, and VRAM from 2735.35 to 2223.35 MiB.
All eight answers matched in text, chunk boundaries and sample counts, with
zero output underflows. These sequential runs are small samples.

## Quality and long inputs

The isolated standard reference and candidates had matching sample counts,
no samples above full scale, and magnitude spectrum cosine similarity of
1.000000 at six decimals. The long trials added four chunks. Peak VRAM was
2329 and 1305 MiB in the original runs, 1297 and 1295 MiB optimized. Larger
inputs can still grow the arena. The worst optimized long-input similarity
was 0.999634 versus 0.999603 for the unchanged control. Maximum RMS difference
was 0.0034 dB in both. No listening test or claim of bit identity.

Rows are turn index (-1 warmup), chunk index, milliseconds, working set,
private commit and VRAM. Quality rows are sample count delta, cosine similarity
of concatenated 512-sample Hann-windowed magnitude spectra, RMS delta in dB,
and count above full scale. Samples are retained for comparison in the isolated
process. Memory sampling runs every 10 ms during synthesis.

## Replay from project root

Use a new reference path for each workload. Run sequentially on an idle GPU.
The isolated harness controls inference threads directly. The pipeline uses
the production executor and real audio driver with silent output.

```powershell
.venv\Scripts\python.exe benchmarks/phase2.py trial_base --reference ref.npz --trace
.venv\Scripts\python.exe benchmarks/phase2.py trial_pattern --reference ref.npz --no-pattern
.venv\Scripts\python.exe benchmarks/phase2.py trial_final --reference ref.npz --no-pattern --same
.venv\Scripts\python.exe benchmarks/phase2.py trial_longbase --reference long.npz --long
.venv\Scripts\python.exe benchmarks/phase2.py trial_long --reference long.npz --long --same --no-pattern
.venv\Scripts\python.exe benchmarks/phase1.py trial_pipeline.json
```
