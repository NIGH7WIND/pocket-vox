"""Windows local benchmark. Run from repo root with the project Python."""
import argparse
import ctypes as c
import hashlib
import json
import os
import statistics
import threading
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd

from pocket_vox.app import initialize
from pocket_vox.audio import PlaybackProgress
from pocket_vox.config import load_config
from pocket_vox.pipeline import respond_pipelined
from pocket_vox.services import ServerManager

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('output', type=Path)
parser.add_argument('--words', type=int)
parser.add_argument('--cache', action='store_true')
parser.add_argument('--prime', action='store_true')
parser.add_argument('--wasapi', action='store_true')
parser.add_argument('--latency', type=float)
parser.add_argument('--nemo-threads', type=int)
parser.add_argument('--old-prompt', action='store_true')
parser.add_argument('--stage', choices=['baseline', 'batch', 'voice', 'preopen'], default='preopen')
args = parser.parse_args()
clock = time.perf_counter
cfg = load_config()
if args.nemo_threads:
    cfg.services.nemo_threads = args.nemo_threads
cfg.llm.temperature = 0
if args.old_prompt:
    cfg.llm.system_prompt = cfg.llm.system_prompt.split("\nUse short, complete spoken sentences.")[0]
cfg.profile.enabled = False
if not all(url.startswith("http://127.0.0.1:") for url in (cfg.llm.url, cfg.asr.url)):
    raise ValueError("Use local servers for this benchmark")


class TrialServers(ServerManager):
    def _spawn(self, name, cmd):
        if name == 'llama-server' and args.stage == 'baseline':
            cmd[cmd.index('-b') + 1] = '2048'
            cmd[cmd.index('-ub') + 1] = '1024'
        return super()._spawn(name, cmd)


manager = TrialServers(cfg)
nv = c.CDLL("nvml.dll")
gpu = c.c_void_p()
if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(gpu)):
    raise RuntimeError("NVML unavailable")
mem = (c.c_ulonglong * 3)()
kernel = c.windll.kernel32
kernel.OpenProcess.restype = c.c_void_p
samples = []
stop = threading.Event()


class Counters(c.Structure):
    _fields_ = [('size', c.c_uint32), ('faults', c.c_uint32)] + [
        (key, c.c_size_t) for key in 'peak rss a b d e f g private'.split()
    ]


def monitor():
    handles = [c.c_void_p(kernel.OpenProcess(0x410, False, pid))
               for pid in [os.getpid(), *(p.pid for _, p in manager._procs)]]
    info = Counters()
    try:
        while not stop.is_set():
            rss = private = 0
            for h in handles:
                if not c.windll.psapi.GetProcessMemoryInfo(h, c.byref(info), c.sizeof(info)):
                    raise OSError('RAM measurement failed')
                rss += info.rss
                private += info.private
            if nv.nvmlDeviceGetMemoryInfo(gpu, c.byref(mem)):
                raise OSError('VRAM measurement failed')
            samples.append([round(x / 2**20, 2) for x in (rss, private, mem[2])])
            stop.wait(.025)
    finally:
        for h in handles:
            kernel.CloseHandle(h)


output = sd.OutputStream
underflows = []


def silent(**kw):
    if args.latency:
        kw['latency'] = args.latency
    if args.wasapi:
        kw['device'] = next(h['default_output_device'] for h in sd.query_hostapis()
                            if h['name'] == 'Windows WASAPI')
        kw['extra_settings'] = sd.WasapiSettings(auto_convert=True)
    callback = kw['callback']

    def discard(out, frames, timing, status):
        if status.output_underflow:
            underflows.append(True)
        try:
            callback(out, frames, timing, status)
        finally:
            out.fill(0)

    return output(**dict(kw, callback=discard))


sd.OutputStream = silent
questions = ['What is the capital of France?', 'Explain gravity in one short sentence.',
             'What is the boiling point of water?', 'Explain a rainbow in one short sentence.']


def cache_trial(llm):
    results = []
    for i, lead in enumerate([None, 1.0, .25, .25, 1.0, None, 1.0, None, .25]):
        history = tuple((f'{i} Explain term {j}', 'A simple example is a useful way to understand this idea. ' * 3)
                        for j in range(6))
        if lead is not None:
            llm.prime_history(history)
            time.sleep(lead)
        start = clock()
        stats = {}
        for _ in llm.stream_chat(history, 'What is two plus two?', threading.Event(), stats):
            stats.setdefault('ttft', round(1000 * (clock() - start), 2))
        results.append(dict(lead=lead, **stats))
    return results


def run(asr, llm, tts):
    if args.stage in ('baseline', 'batch'):
        tts._voice = cfg.tts.voice
    if args.stage != 'preopen':
        tts.sample_rate = None
    if len(manager._procs) != 2:
        raise RuntimeError('Benchmark requires both ports free for RAM accounting')
    inputs = []
    for q in questions:
        data, rate = tts.synthesize(q)
        pcm = np.interp(np.arange(0, len(data), rate / 16000), np.arange(len(data)), data)
        inputs.append((np.clip(pcm, -1, 1) * 32767).astype('<i2').tobytes())
    original = tts.synthesize
    chunks = []

    def capture(text):
        audio, rate = original(text)
        chunks.append([text, len(audio), hashlib.sha256(audio.tobytes()).hexdigest()])
        return audio, rate

    tts.synthesize = capture
    threading.Thread(target=monitor, daemon=True).start()
    rows = []
    for i in range(-1, 8):
        chunks.clear()
        underflows.clear()
        session = asr.start_session()
        data = inputs[i % 4]
        for pos in range(0, len(data), 3200):
            session.send_audio(data[pos:pos + 3200])
            time.sleep(.1)
        start = clock()
        if args.prime:
            llm.prime_history(())
        session.send_audio(bytes(32 * cfg.asr.end_pad_ms))
        q, asr_ms = session.finish()
        if not q:
            raise RuntimeError('Empty transcript')
        progress = PlaybackProgress(q)
        m = respond_pipelined(tts, llm, (), q, start, threading.Event(), progress=progress,
                               end_pad_ms=cfg.tts.end_pad_ms,
                               first_chunk_max_words=args.words or cfg.assistant.first_chunk_max_words,
                               prefer_sentences=args.words is None and cfg.assistant.prefer_sentences)
        row = dict(i=i, q=q, audio=list(chunks), underflows=len(underflows),
                   completed=len(progress.ends),
                   gap=max([0]+[1000*(s-e) for s,e in zip(progress.starts[1:], progress.ends)]),
                   asr=asr_ms, dac=m.playback_start_ms, ttft=m.llm_ttft_ms,
                   chunk=m.llm_1st_chunk_ms, synth=m.chunk1_synth_ms,
                   opening=m.output_start_ms, delay=m.dac_delay_ms, stats=m.server_timings)
        print(i, q, round(m.playback_start_ms), samples[-1])
        if i >= 0:
            rows.append(row)
    result = dict(settings=dict(submit_prime=args.prime, context=cfg.services.llama_ctx_size,
                                nemo_threads=cfg.services.nemo_threads, stage=args.stage,
                                old_prompt=args.old_prompt, words=args.words,
                                prefer_sentences=args.words is None and cfg.assistant.prefer_sentences),
                  rows=rows, peak=np.max(samples, axis=0).tolist(), idle=samples[-1],
                  medians={k: round(statistics.median(r[k] for r in rows), 2)
                           for k in ('asr','dac','ttft','chunk','synth','opening','delay')})
    print(result['peak'], result['medians'])
    if args.cache:
        result['cache'] = cache_trial(llm)
    args.output.write_text(json.dumps(result, indent=2))


try:
    with requests.Session() as http:
        asr, llm, tts = initialize(cfg, manager, http)
        with closing(tts):
            run(asr, llm, tts)
finally:
    stop.set()
    manager.stop()
