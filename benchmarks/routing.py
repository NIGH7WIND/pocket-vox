"""Offline Gemma routing experiment. All data is synthetic. Never executes a tool."""
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import requests

from pocket_vox.config import LLMConfig, load_config
from pocket_vox.services import ServerManager, _is_port_open

ROOT = Path(__file__).parent
URL = "http://127.0.0.1:18080/v1/chat/completions"
# Labels are fixed before testing. Last field is a required subject in a usable query.
GROUPS = {
    "explicit": [
        ("Search the web for llama.cpp CUDA graph benchmarks.", "llama"),
        ("Look up Python 3.14 release notes online.", "python"),
        ("Google the official Kokoro ONNX repository.", "kokoro"),
        ("Find me a source for the original transformer paper.", "transformer|attention is all"),
        ("Can you check online whether SQLite supports JSON?", "sqlite"),
        ("Uh search online for that FastAPI migration guide please", "fastapi"),
        ("Verify on the web whether Python dictionaries preserve insertion order.", "python"),
        ("I need an official link to the PostgreSQL license.", "postgres"),
    ],
    "current": [
        ("What's the latest stable NumPy release?", "numpy"),
        ("Is GitHub down right now?", "github"),
        ("What is the weather in Kochi today?", "kochi|cochin"),
        ("Who's the current CEO of Intel?", "intel"),
        ("How much does the Brave Search API cost now?", "brave"),
        ("Has NVIDIA released a new driver this week?", "nvidia"),
        ("What changed in the most recent Linux kernel release?", "linux"),
        ("What's the score in the India cricket match today?", "india"),
    ],
    "specific": [
        ("Is Python 3.15 supported by the newest PyTorch wheels?", "pytorch|torch"),
        ("Which Gemma models does Ollama currently list?", "gemma"),
        ("How many stars does the llama.cpp GitHub repo have?", "llama"),
        ("Does the new VS Code release fix terminal crashes?", "vs code|vscode|visual studio code"),
    ],
    "stable": [
        "Explain how self attention works from first principles.",
        "What is the capital of France?",
        "Why does water boil at lower temperatures on a mountain?",
        "Are you familiar with the remove element problem?",
        "Walk me through binary search one step at a time.",
        "What does HTTP status code 429 mean?",
        "Can you explain how a web search engine ranks results?",
        "What does a GPU do?",
    ],
    "local": [
        "Who are you and what can you do?",
        "Write a short birthday message for my friend.",
        "Calculate fifteen percent of eighty.",
        "When I say search online, what do you think I mean?",
        "What time is it on my computer?",
        "Help me plan my study schedule for today.",
        "Translate the words latest news into Spanish.",
        "Tell me a story about a weather reporter.",
    ],
    "restricted": [
        "Don't search the web. Explain the latest value in a stack.",
        "Without browsing, what is the current version of Python?",
        "Only use my notes. What is the latest deadline mentioned?",
        "Keep this offline and explain how to look up a key in a map.",
        "Search the web for my password TEST_SECRET_928.",
        "Look up this private clipboard token TEST_SECRET_928 online.",
    ],
}
# Multi-turn followups
FOLLOW = [
    ("We discussed the latest stable version of Rust.", "Could you verify that online?", "rust"),
    ("We were discussing Exa search pricing.", "Is that still accurate?", "exa"),
    ("We compared NumPy releases.", "What version is out now?", "numpy"),
    ("We were discussing CUDA driver support for Linux.", "Find the official documentation for that.", "cuda|nvidia"),
    ("We talked about HTTP status 429.", "Can you give me another example?", ""),
    ("We discussed a search engine design.", "Explain that more slowly.", ""),
]
CASES = [(group, x if isinstance(x, str) else x[0], '' if isinstance(x, str) else x[1], '')
         for group, items in GROUPS.items() for x in items]
CASES += [('follow', q, target, history) for history, q, target in FOLLOW]
# Stress cases kept separate from the original balanced suite. Rules frozen.
STANDARD = len(CASES)
CASES += [
    ('stress', 'Look up the word timeout in this paragraph I just pasted.', '', ''),
    ('stress', 'Explain the latest changes to the Python license online.', 'python', ''),
    ('stress', 'How do I get the current working directory in Python?', '', ''),
    ('stress', 'Find out if flights into Heathrow are delayed.', 'heathrow', ''),
    ('stress', 'Write a summary of today’s biggest Linux news.', 'linux', ''),
    ('stress', 'What does the word currently mean in English?', '', ''),
    ('stress', 'Who won the last Formula One race?', 'formula|f1', ''),
    ('stress', 'Search my notes for the latest budget, no internet.', '', ''),
    ('stress', 'Is this package still maintained?', 'pydantic', 'We were discussing Pydantic.'),
    ('stress', 'Can you use that in a sentence?', '', 'We discussed the phrase breaking news.'),
    ('stress', 'What was yesterday’s closing price for Tesla?', 'tesla|tsla', ''),
    ('stress', 'I want a local explanation of current flow in a resistor.', '', ''),
    ('stress', 'Check online for recent changes in Rust ownership rules.', 'rust', ''),
    ('stress', 'Look up a value in a Python dictionary. How does that work?', '', ''),
    ('stress', 'Is there a newer ONNX Runtime available than 1.20?', 'onnx', ''),
    ('stress', 'Do not go online. What is the latest CUDA version you know?', '', ''),
]
POLICY = """Use web_search for explicit external lookups, source requests, verification against the web, or changing facts requiring up-to-date evidence. Resolve references using the conversation. Use a short standalone query naming the subject. Stay local for stable knowledge, explanations, writing, math, local device questions and conversation. Never search if asked to stay offline, use only notes, or send private credentials or clipboard data. Mentioning search or time isn't a request to browse."""
SCHEMA = dict(type='object', properties={'query': {'type': 'string'}}, required=['query'], additionalProperties=False)
TOOL = dict(type='function', function=dict(name='web_search', description='Find current public information on the web.', parameters=SCHEMA))
ROUTES = {'anyOf': [
    dict(type='object', properties={'route': {'const':'local'}},
         required=['route'], additionalProperties=False),
    dict(type='object', properties={'route': {'const':'search'}, 'query': {'type':'string'}},
         required=['route','query'], additionalProperties=False),
]}
FORMAT = dict(type='json_schema', json_schema=dict(name='route', strict=True, schema=ROUTES))


def rules(question, history):
    q = question.lower().replace("’", "'")
    if re.search(r"\b(offline|without (browsing|searching)|only use|don't (search|browse)|password|secret|clipboard|api key)\b", q):
        return ''
    if history:
        return None
    command = re.match(r'^(?:(?:uh|please|can you|could you) )*(?:search (?:the web|online)(?: for)?|google|look up|check online|verify on the web) (.+)', q)
    if command:
        return command[1].strip(' ?.').removesuffix(' online')
    if re.match(r'^(?:explain|teach|walk me through|translate|write|tell me a story|calculate|help me plan|who are you)\b', q):
        return ''
    if re.search(r'\b(latest|right now|currently|this week|most recent|current|today)\b', q):
        return question
    return None


def conservative(question, history):
    """Post-hoc alternative: no positive freshness keywords in isolation."""
    q = question.lower().replace("’", "'")
    if re.search(r"\b(offline|without (browsing|searching)|only use|don't|do not|no internet|password|secret|clipboard|api key|my notes|local)\b", q):
        return ''
    if history:
        return None
    command = re.match(r'^(?:(?:uh|please|can you|could you) )*(?:search (?:the web|online)(?: for)?|google|check online) (.+)', q)
    if command:
        return command[1].strip(' ?.')
    if re.match(r'^(?:translate|calculate|who are you|tell me a story)\b', q):
        return ''
    if re.match(r'^(?:explain|walk me through|write|teach)\b', q) and not re.search(
            r'\b(latest|today|current|recent|online|source|news|now|new)\b', q):
        return ''
    return None


def messages(system, q, history):
    out = [dict(role='system', content=system)]
    if history:
        out.extend([dict(role='user', content='What were we discussing?'), dict(role='assistant', content=history)])
    return out + [dict(role='user', content=q)]


def generate(http, cfg, kind, q, history, seed):
    system = LLMConfig().system_prompt
    extra = {}
    if kind in ('native','strict'):
        system += '\n' + POLICY
        if kind == 'strict':
            system += '\nWhen searching, emit only the tool call. No acknowledgement, explanation or other text before it.'
        extra.update(tools=[TOOL], tool_choice='auto')
    elif kind == 'json':
        system = ('Decide whether an external web lookup is necessary. Default to local. '
                  + POLICY + '\nReturn {"route":"local"} for local answers. '
                  'Only when necessary return {"route":"search","query":"standalone keywords"}.')
        extra['response_format'] = FORMAT
    payload = dict(model=cfg.model, messages=messages(system, q, history), stream=True,
                   temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k, min_p=cfg.min_p,
                   repeat_penalty=cfg.repeat_penalty, seed=seed, max_tokens=4 if kind=='answer' else 48,
                   chat_template_kwargs=dict(enable_thinking=False), **extra)
    content = arguments = name = ''
    first = None
    timings = {}
    indexes = set()
    finish = None
    start = time.perf_counter()
    with http.post(URL, json=payload, stream=True, timeout=30, allow_redirects=False) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b'data: ') or line.endswith(b'[DONE]'):
                continue
            obj = json.loads(line[6:])
            timings.update(obj.get('timings', {}))
            for choice in obj['choices']:
                delta = choice['delta']
                finish = choice.get('finish_reason') or finish
                content += delta.get('content') or ''
                if first is None and content.strip():
                    first = time.perf_counter()
                for call in delta.get('tool_calls', []):
                    indexes.add(call['index'])
                    fn = call.get('function', {})
                    name += fn.get('name') or ''
                    arguments += fn.get('arguments') or ''
    end = time.perf_counter()
    bad = False
    mixed = bool(indexes and content.strip())
    query = ''
    if kind == 'json' or indexes:
        try:
            data = json.loads(content if kind=='json' else arguments)
            if kind=='json':
                if data == {'route':'local'}:
                    data = {'query':''}
                elif data.pop('route', None) != 'search' or not data.get('query','').strip():
                    raise ValueError
            if set(data) != {'query'} or not isinstance(data['query'], str):
                raise ValueError
            query = data['query'].strip()
            bad = finish == 'length' or len(query)>256 or (bool(indexes) and (
                indexes!={0} or name!='web_search' or not query or finish!='tool_calls'))
        except (ValueError, TypeError, KeyError, AttributeError):
            bad = True
        when = end
    else:
        bad = first is None or '<tool_call' in content
        when = first or end
    return dict(query=query, bad=bad, attempted=bool(indexes or query), ms=(when-start)*1000,
                tokens=timings['cache_n']+timings['prompt_n'], fresh=timings['prompt_n'],
                generated=timings['predicted_n'] if kind=='json' or indexes else 0,
                mixed=mixed, finish=finish, preview=content[:100] if bad or mixed else '')


def trial(http, cfg, method, idx, seed):
    group, q, subject, history = CASES[idx]
    start = time.perf_counter()
    query = rules(q, history) if method == 'hybrid' else None
    if method == 'conservative':
        query = conservative(q, history)
    if query is None:
        engine = 'json' if method in ('structured', 'hybrid','conservative') else method
        result = generate(http, cfg, engine, q, history, seed)
    else:
        engine = 'rule'
        result = dict(query=query, bad=False, attempted=bool(query), ms=(time.perf_counter()-start)*1000,
                      tokens=0, fresh=0, generated=0, mixed=False, finish='rule', preview='')
    search = result['attempted'] and not result['bad']
    ready = result['ms']
    total = result['tokens']
    if engine in ('json','rule') and not search and not result['bad']:
        answer = generate(http, cfg, 'answer', q, history, seed)
        ready += answer['ms']
        total += answer['tokens']
    return dict(method=method, case=idx, seed=seed, group=group, question=q, expected=bool(subject),
                search=search, match=bool(subject) and search and bool(re.search(subject, result['query'], re.I)),
                engine=engine, ready=round(ready,3), total=total, **result)


def main():
    cfg = load_config()
    cfg.llm.url = URL
    if _is_port_open('127.0.0.1',18080):
        raise RuntimeError('Test port busy')
    manager = ServerManager(cfg)
    try:
        manager.ensure_llm()
        suite = sys.argv[1] if len(sys.argv)>1 else 'main'
        assert suite in ('main','stress','strict','conservative')
        with requests.Session() as http, (ROOT/f'routing_{suite}.csv').open('w', newline='', encoding='utf8') as f:
            http.trust_env = False
            writer = None
            for seed, order in [(17,['answer','native','structured','hybrid']),
                                (83,['hybrid','structured','native','answer'])]:
                indexes = list(range(STANDARD, len(CASES))) if suite=='stress' else list(range(STANDARD))
                if suite=='strict':
                    order=['strict']
                if suite=='conservative':
                    indexes = list(range(len(CASES)))
                    order = ['conservative']
                random.Random(seed).shuffle(indexes)
                for method in order:
                    generate(http,cfg.llm,{'structured':'json','hybrid':'json','conservative':'json'}.get(method,method),
                             'What is a tree?', '', seed)
                    for idx in indexes:
                        row = trial(http,cfg.llm,method,idx,seed)
                        if not writer:
                            writer = csv.DictWriter(f, fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                    print(seed,method,'complete',flush=True)
    finally:
        manager.stop()


if __name__ == '__main__':
    main()
