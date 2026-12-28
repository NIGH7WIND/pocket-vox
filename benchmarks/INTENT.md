# Web search intent benchmark

80 previously unused synthetic prompts, balanced between local and web, shuffled twice with seeds 17 and 83. The same 80 prompts recur across passes. Accuracy counts invalid outputs as errors. False triggers use the 80 local trials as denominator. Recall uses the 80 web trials.

| Router | Correct | False searches | Web recall | Invalid | Route median / p90 ms | Peak RSS MiB | Peak device VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU TF-IDF logistic | 124/160 | 16/80 | 60/80 | 0 | 0.101 / 0.138 | 2096.5 | 1626.7 |
| Gemma S/L | 92/160 | 60/80 | 72/80 | 0 | 98.8 / 117.2 | 2146.4 | 1626.7 |
| Conservative hybrid | 121/160 | 2/80 | 51/80 | 26 | 306.0 / 624.2 | 2149.8 | 1626.7 |

Gemma 4 E2B QAT UD-Q4_K_XL stayed resident at 16,384 context and temperature 0.7. Each method ran separately with warmup. Sampled peak combined Python and server working set rose 2.0, 52.0 and 55.4 MiB above respective warm baselines. CPU training added 0.9 MiB to Python RSS immediately after training. Peaks include local answer starts and may miss brief allocations. Device readings include other GPU users.

The CPU model learned only from the 64 old routing cases. Gemma emitted a grammar-constrained letter. The hybrid handled 38 trials by rule and 122 via JSON. All 26 invalid decisions reached the 48-token cap, including 18 web and 8 local trials. Treating invalid as local would give 129/160 correct while preserving the same web recall. Decisions changed between passes on 0, 2 and 5 prompts respectively.

Median time through first local answer text on correctly routed local trials was 72.1, 175.1 and 343.0 ms respectively. These subsets differ. CPU and single-token decisions still need query construction for contextual searches. Hybrid JSON includes query generation. No retrieval, ASR or TTS was timed.

Each method triggered on synthetic credentials. Block sensitive and offline requests before any external dispatch. Evaluate any tuning on fresh data. The three-decision CPU lead over hybrid is inconclusive.

## Reproduce from repository root

Running these commands replaces the corresponding raw CSV and JSON measurements. The holdout is in intent_holdout.csv.

```powershell
.venv\Scripts\python.exe benchmarks/intent_bench.py cpu
.venv\Scripts\python.exe benchmarks/intent_bench.py token
.venv\Scripts\python.exe benchmarks/intent_bench.py hybrid
.venv\Scripts\python.exe benchmarks/intent_summary.py
```
