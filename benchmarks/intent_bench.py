"""Standalone local-only intent benchmark. No external APIs, retrieval or voice playback."""
import argparse
import csv
import ctypes as c
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import requests
from routing import CASES, POLICY, URL, conservative, generate, messages
from pocket_vox.config import load_config
from pocket_vox.services import ServerManager, _is_port_open

ROOT = Path(__file__).parent
SYSTEM = 'Choose one letter: S for web_search or L for local. ' + POLICY
SEEDS = (17, 83)


def features(q, history):
    words = re.findall(r"[a-z0-9']+", q.lower().replace("’", "'"))
    counts = Counter('w:'+w for w in words)
    counts.update('b:'+x+' '+y for x,y in zip(words,words[1:]))
    for word in words:
        padded = '^'+word+'$'
        for i in range(len(padded)-2):
            counts['c:'+padded[i:i+3]] += .35
    if history:
        counts['follow'] = 1
        counts.update({'h:'+w:.3 for w in re.findall('[a-z]+', history.lower())})
    return counts


def vector(counts, idf):
    v = {k:n*idf[k] for k,n in counts.items() if k in idf}
    norm = math.sqrt(sum(x*x for x in v.values())) or 1
    return {k:x/norm for k,x in v.items()}


def train(cases=CASES):
    # Word unigrams, bigrams and character trigrams. No pretrained weights.
    docs = [(features(q,h),bool(label)) for _,q,label,h in cases]
    freq = Counter(k for d,_ in docs for k in d)
    idf = {k:1+math.log((1+len(docs))/(1+n)) for k,n in freq.items()}
    data = [(vector(d,idf),label) for d,label in docs]
    w = dict.fromkeys(idf,0.)
    bias = 0.
    for _ in range(200):
        grad = Counter()
        error = 0.
        for v,label in data:
            score = bias + sum(w[k]*x for k,x in v.items())
            residual = label - 1/(1+math.exp(-score))
            error += residual
            for k,x in v.items():
                grad[k] += x*residual
        bias += error/len(docs)
        for k in w:
            w[k] += .5*(grad[k]-.2*w[k])
    return w,idf,bias


def classify(model,q,h):
    weights,idf,bias = model
    v = vector(features(q,h),idf)
    return bias + sum(weights[k]*x for k,x in v.items()) >= 0


def token(http,cfg,q,h,seed):
    body = dict(model=cfg.model, messages=messages(SYSTEM,q,h), grammar='root ::= "S" | "L"',
                max_tokens=1, chat_template_kwargs={'enable_thinking':False},seed=seed,
                temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p, min_p=cfg.min_p,
                repeat_penalty=cfg.repeat_penalty)
    reply = http.post(URL,json=body,timeout=30,allow_redirects=False)
    reply.raise_for_status()
    data = reply.json()
    choice = data['choices'][0]['message'].get('content','')
    usage = data['usage']
    bad = choice not in ('L','S') or usage['completion_tokens']!=1
    return choice=='S',bad,usage['prompt_tokens'],usage['completion_tokens']


class Counters(c.Structure):
    _fields_ = [('size',c.c_uint32),('faults',c.c_uint32)] + [
        (key,c.c_size_t) for key in 'peak rss a b d e f g private'.split()]


@contextmanager
def monitor(pid):
    nv = c.CDLL('nvml.dll')
    gpu = c.c_void_p()
    if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0,c.byref(gpu)):
        raise RuntimeError('NVML unavailable')
    kernel = c.windll.kernel32
    kernel.OpenProcess.restype = c.c_void_p
    handles = [c.c_void_p(kernel.OpenProcess(0x410,False,p)) for p in (os.getpid(),pid)]
    def sample():
        rss = []
        for handle in handles:
            info = Counters()
            if not c.windll.psapi.GetProcessMemoryInfo(handle,c.byref(info),c.sizeof(info)):
                raise OSError('RAM measurement failed')
            rss.append(info.rss)
        mem = (c.c_ulonglong*3)()
        if nv.nvmlDeviceGetMemoryInfo(gpu,c.byref(mem)):
            raise OSError('VRAM measurement failed')
        return [round(x/2**20,3) for x in (rss[0],rss[1],sum(rss),mem[2])]
    stop = threading.Event()
    samples = []
    def worker():
        while not stop.wait(.02):
            samples.append(sample())
    t = threading.Thread(target=worker)
    t.start()
    try:
        yield samples, sample
    finally:
        stop.set()
        t.join()
        for handle in handles:
            kernel.CloseHandle(handle)
        nv.nvmlShutdown()


def trial(method, model, http, cfg, item, seed):
    q,h = item['question'],item['history']
    start = time.perf_counter()
    engine = method
    if method=='cpu':
        search,bad,tokens,out = classify(model,q,h),False,0,0
    elif method=='token':
        search,bad,tokens,out = token(http,cfg,q,h,seed)
    else:
        direct = conservative(q,h)
        if direct is None:
            engine = 'json'
            result = generate(http,cfg,'json',q,h,seed)
            search,bad,tokens,out = result['attempted'],result['bad'],result['tokens'],result['generated']
        else:
            engine = 'rule'
            search,bad,tokens,out = bool(direct),False,0,0
    route_ms = (time.perf_counter()-start)*1000
    answer_ms = None
    if not bad and not search:
        answer = generate(http,cfg,'answer',q,h,seed)
        if not answer['bad']:
            answer_ms = round(route_ms + answer['ms'],3)
    return dict(seed=seed,method=method,engine=engine,predicted='invalid' if bad else 'search' if search else 'local',
                route_ms=round(route_ms,5),answer_ms=answer_ms,input_tokens=tokens,output_tokens=out,**item)


def main(method, prefix='intent', cases=CASES, runner=trial, learned=('cpu',)):
    cfg = load_config()
    cfg.llm.url = URL
    items = list(csv.DictReader((ROOT/f'{prefix}_holdout.csv').open(encoding='utf8')))
    norm = lambda s: re.sub(r'[^a-z0-9]','',s.lower())
    fresh = {norm(r['question']) for r in items}
    assert len(fresh)==len(items) and fresh.isdisjoint(norm(q) for _,q,_,_ in cases)
    assert not _is_port_open('127.0.0.1',18080)
    manager = ServerManager(cfg)
    try:
        manager.ensure_llm()
        with requests.Session() as http, monitor(manager._procs[0][1].pid) as (samples,sample):
            http.trust_env = False
            for i in range(3):
                generate(http,cfg.llm,'answer','What is a tree?', '',i)
            base = sample()
            model = train(cases) if method in learned else None
            after_train = sample()
            runner(method,model,http,cfg.llm,dict(question='Explain recursion.',history=''),17)
            samples.clear()
            with (ROOT/f'{prefix}_{method}.csv').open('w',encoding='utf8',newline='') as f:
                writer = None
                for seed in SEEDS:
                    order = list(items)
                    random.Random(seed).shuffle(order)
                    for item in order:
                        row = runner(method,model,http,cfg.llm,item,seed)
                        if writer is None:
                            writer = csv.DictWriter(f,fieldnames=row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                        f.flush()
                    print(method,seed,'done',flush=True)
            report = dict(context=cfg.services.llama_ctx_size, model=cfg.llm.model,
                          temperature=cfg.llm.temperature,base=base,after_train=after_train,
                          peak=list(map(max,zip(*samples))),samples=len(samples))
            print(report)
            (ROOT/f'{prefix}_{method}.json').write_text(json.dumps(report,indent=2))
    finally:
        manager.stop()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=('hybrid','cpu','token'))
    main(parser.parse_args().method)
