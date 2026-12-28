# Pocket Vox search trial, 28 December 2026

**Exa Lite is the preferred candidate for technical lookups.** Tavily
Ultra-Fast had the lowest median delay. No search provider is enabled in the app.

| Mode | Median search ms | Slowest search ms | Median search to DAC ms | Median tokens | Evidence hits | Current releases | Correct answer text |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exa Lite | 356 | 536 | 1128 | 275 | 8/8 | 4/4 | 5/8 |
| Exa Auto | 464 | 592 | 1153 | 280 | 8/8 | 4/4 | 5/8 |
| Tavily Ultra-Fast | 314 | 660 | 1003 | 244 | 5/8 | 1/4 | 5/8 |
| Tavily Fast | 694 | 1033 | 1470 | 246 | 6/8 | 2/4 | 5/8 |
| Tavily Basic | 882 | 985 | 1656 | 256 | 6/8 | 2/4 | 5/8 |

## What was measured

Eight fixed public technical questions per mode, one call each with rotating
mode order and reused connections. Results are a small local sample, not
a general ranking for news, other regions or open-ended questions.
Search time includes the network round trip and response download.
The second clock starts immediately before search and ends at estimated first
audio delivery using the real output driver, silenced after the callback.
It includes excerpt selection, local Gemma token counting, prompt evaluation,
generation to first phrase, Kokoro and audio startup. It excludes ASR, search
routing, acknowledgements and physical speaker measurements. No conversation
history, clipboard or profile was supplied. The Gemma E2B server had 16,384
tokens, greedy decoding and a 60-token answer cap. Full answers are logged
as text, not evaluated for pronunciation. Refusals are included in timing.

Relevance is an answer-bearing retrieval proxy. An evidence hit means the
expected value appears in the bounded title, domain or excerpt. It does not
prove entailment. For example, a page title mentioning Python 3.10 may omit
the feature itself. Freshness is the subset matching four [PyPI versions](search_runs/versions.json)
fetched directly before testing. FastAPI 0.169.1 was released the day before.
Only Exa returned all four, with pypi.org first each time. The other
questions concern PostgreSQL, Kokoro, HTTP 429 and Python pattern matching.

Correct answers were reviewed from [the CSV](search_results.csv).
The raw JSON 'correct' flag is only a numeric match. Both Exa runs returned
24000 without units when asked for kHz. This fails manual scoring, as do
abstentions. Both also declined to verify Requests and Python. Tavily Fast
gave a stale FastAPI version, and Basic gave a stale NumPy version.

## Context and cost

At most three excerpts, 320 input tokens total for evidence only. No pages
or long URLs were passed to Gemma. A second local replay kept only the first
two distinct hosts and a 160-token ceiling. The number of evidence hits fell
from 33 to 26 out of 40. This changed both source selection and length.
It cannot isolate the effect of token count alone. The replay used no search
requests. The CSV includes both outputs. Local raw snippets are git-ignored.

Exa reported $0.032 Lite and $0.056 Auto in credit value. Tavily reported
one credit per successful call, 24 total. Its usage endpoint reported zero
pay-as-you-go usage and a plan counter still at zero when rechecked.
No upgrades or billing changes were made.

## Reproduction

The standalone script reads keys from .env only for live API calls. The
commands below use the project Python from the repository root. Review free
balances first. Cached rows prevent duplicate requests. Use a fresh workspace
for a new trial and keep its version snapshot with the corresponding results.

```powershell
.venv\Scripts\python.exe benchmarks/search_bench.py usage
.venv\Scripts\python.exe benchmarks/search_bench.py truth
.venv\Scripts\python.exe benchmarks/search_bench.py run --confirmed-free-exa
.venv\Scripts\python.exe benchmarks/search_bench.py compact
.venv\Scripts\python.exe benchmarks/search_bench.py export
```
