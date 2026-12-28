"""Measure llama-server prompt evaluation after idle and after a warm request."""
import ctypes as c
import json
import statistics
import threading
import time
from pathlib import Path

import requests
from pocket_vox.config import load_config
from pocket_vox.providers import LLMClient
from pocket_vox.services import ServerManager, _is_port_open

cfg = load_config()
cfg.llm.url = 'http://127.0.0.1:18080/v1/chat/completions'
cfg.llm.temperature = 0
cfg.llm.max_tokens = 12
manager = ServerManager(cfg)
nv = c.CDLL('nvml.dll')
gpu = c.c_void_p()
if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(gpu)):
    raise RuntimeError('NVML unavailable')


def mhz():
    value = c.c_uint()
    if nv.nvmlDeviceGetClockInfo(gpu, 1, c.byref(value)):
        raise OSError('GPU clock read failed')
    return value.value


rows = []
questions = ['What is the capital of France', 'Explain gravity in one short sentence',
             'What is the boiling point of water', 'Explain a rainbow in one short sentence']
if _is_port_open('127.0.0.1', 18080):
    raise RuntimeError('Test port busy')
try:
    manager.ensure_llm()
    with requests.Session() as http:
        llm = LLMClient(cfg.llm, http)
        llm.warmup()
        for i in range(8):
            time.sleep(3)
            for mode in (('idle', 'hot') if i % 2 == 0 else ('prime', 'hot')):
                before = mhz()
                if mode == 'prime':
                    llm.prime_history(())
                    time.sleep(.18)
                row = dict(mode=mode, before=before, start=mhz())
                start = time.perf_counter()
                for token in llm.stream_chat((), questions[(i//2 + (mode=='hot'))%4], threading.Event(), row):
                    if 'ttft' not in row:
                        row.update(ttft=round((time.perf_counter()-start)*1000,2), first=mhz())
                print(row, flush=True)
                rows.append(row)
finally:
    manager.stop()
Path('benchmarks/scheduling.json').write_text(json.dumps(rows, indent=2))
