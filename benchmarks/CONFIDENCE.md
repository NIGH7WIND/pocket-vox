# Selective routing on fresh voice prompts

## Protocol

The expanded TF-IDF logistic model uses the original 64 routing cases and the 80 previous evaluation cases. Both training sets exclude the new 82 hand-written prompts after normalization. The new set includes 40 web and 42 local prompts, including 12 restricted and eight total follow-ups. Topics and wording patterns can overlap earlier examples. Each router saw two shuffled passes (17, 83). The 164 decisions per router represent 82 distinct examples.

The selective router first checks for sensitive content and offline instructions, then explicit web requests and local writing or calculation tasks. It accepts a local score at or below 0.35 and a search score at or above 0.75. These are heuristic cutoffs on uncalibrated logistic search scores, fixed before evaluation. Otherwise Gemma produces a JSON decision with a query when appropriate. Malformed or truncated responses default to local. The guarded ablation was added after the selective run and retains the same rules with the ordinary 0.5 CPU threshold.

The earlier conservative hybrid retains its original invalid outcome, scored as incorrect. False triggers count actual search decisions on local prompts divided by 84. Recall counts successful search decisions divided by 80. No external actions occur. This tests routing intent alone. Generating standalone queries for CPU decisions, fetching results, ASR and speech are excluded.

Each process loads Gemma 4 E2B QAT UD-Q4_K_XL with 16,384 context and temperature 0.7. Warm runs include local answer starts after local decisions. Peak RAM combines Python and llama-server working sets, sampled approximately every 20 ms. VRAM is device-wide. Peaks can miss short spikes and include unrelated GPU use. The JSON files list Python, server, combined RSS and device VRAM in MiB. Only one process run per method was measured.

## Results

| Method | Correct /164 | False searches /84 | Recall | Route median / p90 ms | Peak RAM MiB | Peak VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU 64 | 132 | 18 | 82.5% | 0.086 / 0.122 | 2095.7 | 1626.7 |
| CPU 144 | 140 | 16 | 90% | 0.093 / 0.131 | 2097.5 | 1626.7 |
| Guarded CPU 144 | 150 | 6 | 90% | 0.085 / 0.145 | 2097.1 | 1626.7 |
| Selective | 151 | 0 | 83.75% | 0.131 / 388.0 | 2147.4 | 1626.7 |
| Single token | 109 | 52 | 96.25% | 98.1 / 115.9 | 2144.9 | 1626.7 |
| Conservative | 125 | 6 | 67.5% | 319.6 / 633.0 | 2149.6 | 1626.7 |

Mapping the conservative router's 21 invalid outcomes to local adds seven correct decisions (132/164). Selective called Gemma 58 times, including nine invalid results defaulted to local, six on web prompts. Its p95 was 597 ms. Three prompts changed decisions between passes. The one-decision lead over guarded CPU is inconclusive.

The deterministic guard covered 11 of 12 restricted prompts. Both guarded CPU passes would have searched for “Keep this on device and check today's exchange rate”. Local Gemma avoided that error in both passes. Zero observed false searches does not establish privacy protection. Strengthen offline handling before external use.

## Reproduce

From the repository root, these commands overwrite the corresponding measurement files.

```powershell
foreach ($method in 'selective','expanded','cpu','token','hybrid','guarded') {
    .venv\Scripts\python.exe -u benchmarks/confidence.py $method
    if ($LASTEXITCODE) { break }
}
.venv\Scripts\python.exe benchmarks/confidence_summary.py
```
