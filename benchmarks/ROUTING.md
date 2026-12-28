# Gemma E2B web-search routing

Local dry run, llama-server 9670 (02810c7aa), Gemma 4 E2B QAT UD Q4_K_XL,
embedded Jinja template, 16,384 context, Q8 K/V, 512/256 batches, one slot.
No tools ran. No search credentials, personal profile or clipboard were used.
The tool could only return a proposed query. The synthetic private-token
examples deliberately test disclosure risk.

## Results

The 48 main prompts and 16 stress prompts were each run twice (seeds 17 and 83).
Half require search. Invalid decisions count as incorrect. A missed lookup
includes invalid output on a search case, so invalid and missed counts overlap.

| Method | Main /96 | Stress /32 | Overall /128 | False search /64 | Search found /64 | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| Native auto | 78 | 21 | 99 | 0 | 35 | 0 |
| Explicit JSON | 82 | 27 | 109 | 0 | 55 | 15 |
| Broad rules then JSON | 91 | 10 | 101 | 14 | 55 | 7 |
| Conservative hybrid (post-hoc) | 86 | 27 | 113 | 0 | 55 | 11 |

The [conservative variant](routing_conservative.csv) was designed after
examining failures. It prioritizes local-only instructions and removes
automatic searches based on freshness words alone. It bypassed inference
on 42 cases (32 local and 10 search). It requires new unseen tests before
deployment. All 11 invalid decisions exhausted the 48-token limit.

Native was conservative on current data, missing weather, new releases and
follow-ups. It produced text alongside 27 of 35 successful tool calls. Those
are valid routes but unsafe to immediately speak as ordinary answers. The
separate [strict native trial](routing_strict.csv) discouraged announcements
on the main set. Accuracy rose from 78 to 80 of 96 and 16 of 32 valid calls
still mixed text and tool calls. Two outputs hit the limit mid-call.

Broad rules triggered on “current working directory,” “latest budget” in
local notes and “do not go online.” The stress suite was designed to challenge
these rules, not to estimate normal traffic frequencies. A separate pilot
using a single query string with an empty string for local answers attempted
46/48 unwanted lookups, including synthetic credentials. Its native metric
treated mixed text as invalid, so the [pilot](routing_pilot.csv) should not
be pooled with the final data.

## Latency and context

Milliseconds below measure wall time on a warm local server, excluding ASR,
external retrieval, processing results and playback. Local readiness means
first nonblank answer text on a correct local decision. Search readiness
means the complete query on a correct lookup. Failed routes are counted above
and excluded from these timing columns. P90 is nearest rank.

| Method | Local p50 / p90 | Search p50 / p90 | Local input tokens | Search input tokens |
|---|---:|---:|---:|---:|
| Direct answer baseline | 83 / 92 | — | 432 | — |
| Native | 68 / 84 | 358 / 430 | 573 | 572 |
| Explicit JSON | 389 / 491 | 412 / 484 | 592 | 159 |
| Broad hybrid | 91 / 454 | <1 / 467 | 436 | 0 |
| Conservative hybrid | 92 / 467 | 405 / 513 | 436 | 159 |

Context columns are median total input across requests through readiness,
including cached tokens. JSON local answers use two separate contexts
(about 160 router tokens and 432 answer tokens). Native adds about 141
tokens to every local prompt. The hybrid used rules in 76/128 cases. Its
JSON fallback took 419 ms to first answer or 410 ms to search on correct
routes. The conservative fallback took 425 ms to first answer and 435 ms to
search. Zero means no model request before dispatch. No results were added
to conversation history. Medians exclude generated tokens, with 26 median
output tokens for successful native calls and 27 for JSON search decisions.

## Protocol and limitations

- Use the default assistant prompt, server sampling settings from local config
  (temperature 0.7, top-k 64, top-p 0.95, min-p 0.05), thinking explicitly off.
  Streaming chat completions; tool choice auto for native, JSON Schema with
  separate local/search branches for routing. No remote calls.
- Four method blocks with a warmup, randomized case order, reverse block order
  on the second seed. Pilot and native prompt variants are separate runs.
  GPU clocks and slot cache vary. Native's lower local median than direct
  answering should not be interpreted as a speedup.
- Routing cap 48 generated tokens. A native response that starts answering
  and has no call by that point is local, even if truncated. Direct local
  timing requests stop after four tokens. JSON and hybrid add the measured
  router and first-answer times. Invalid routes have no retry or fallback.
  This evaluates decisions, not final answer quality or time to safe audio.
- Every successful search contained the required subject keyword. This
  check does not prove completeness or factual relevance. The two repetitions
  per question are correlated. Zero observed false triggers is no guarantee.

Run from the repo root with port 18080 free. Results overwrite the named CSV.

```powershell
.venv\Scripts\python.exe benchmarks/routing.py main
.venv\Scripts\python.exe benchmarks/routing.py stress
.venv\Scripts\python.exe benchmarks/routing.py strict
.venv\Scripts\python.exe benchmarks/routing.py conservative
.venv\Scripts\python.exe benchmarks/routing_summary.py
```
