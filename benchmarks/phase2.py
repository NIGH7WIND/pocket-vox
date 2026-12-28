"""Isolated Windows CUDA benchmark. Run from repo root using the project Python."""
import argparse
import ctypes as c
import json
import statistics as stats
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from pocket_vox.config import load_config
from pocket_vox.providers import KokoroTTS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('name')
parser.add_argument('--single', action='store_true')
parser.add_argument('--same', action='store_true')
parser.add_argument('--exact', action='store_true')
parser.add_argument('--heuristic', action='store_true')
parser.add_argument('--threads', type=int)
parser.add_argument('--no-pattern', action='store_true')
parser.add_argument('--small-workspace', action='store_true')
parser.add_argument('--long', action='store_true')
parser.add_argument('--trace', action='store_true')
parser.add_argument('--reference', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).parent
nv = c.CDLL('nvml.dll')
gpu = c.c_void_p()
if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, c.byref(gpu)):
    raise RuntimeError('NVML unavailable')
kernel = c.windll.kernel32
handle = c.c_void_p(kernel.GetCurrentProcess())


class Counters(c.Structure):
    _fields_ = [('size', c.c_uint32), ('faults', c.c_uint32)] + [
        (key, c.c_size_t) for key in 'peak rss a b d e f g private'.split()
    ]


def memory():
    info = Counters()
    if not c.windll.psapi.GetProcessMemoryInfo(handle, c.byref(info), c.sizeof(info)):
        raise OSError('RAM measurement failed')
    data = (c.c_ulonglong * 3)()
    if nv.nvmlDeviceGetMemoryInfo(gpu, c.byref(data)):
        raise OSError('NVML failed')
    return [round(x / 2**20, 2) for x in (info.rss, info.private, data[2])]


samples = []
stop = threading.Event()


def monitor():
    while not stop.wait(.01):
        samples.append(memory())


def session(path, providers, **kwargs):
    # Override the production settings to replay each candidate independently.
    options = ort.SessionOptions()
    options.enable_mem_pattern = not args.no_pattern
    if args.threads:
        options.intra_op_num_threads = args.threads
    cuda = {}
    if args.small_workspace:
        cuda['cudnn_conv_use_max_workspace'] = '0'
    if args.exact:
        cuda['arena_extend_strategy'] = 'kSameAsRequested'
    if args.heuristic:
        cuda['cudnn_conv_algo_search'] = 'HEURISTIC'
    return original(path, sess_options=options,
                    providers=[('CUDAExecutionProvider', cuda), 'CPUExecutionProvider'])


if args.trace:
    ort.set_default_logger_severity(1)
original = ort.InferenceSession
cfg = load_config().tts
cfg.device = 'cuda'
before = memory()
ort.InferenceSession = session
try:
    tts = KokoroTTS(cfg)
finally:
    ort.InferenceSession = original
# The harness controls thread lifetime and calls _synthesize directly.
tts.close()
opts = tts._kokoro.sess.get_provider_options()['CUDAExecutionProvider']
data = json.loads((root / 'preopen.json').read_text())['rows']
if args.long:
    sentence = ('The morning train crossed a wide river and passed through the quiet town '
                'before reaching the station where several families were waiting to begin '
                'their journey across the hills and along the coast to the next village.')
    data += [{'audio': [[sentence]]}, {'audio': [[sentence[:110]]]}] * 2
for text in ['Warm up.', 'What is the capital of France?', 'Explain gravity in one short sentence.',
             'What is the boiling point of water?', 'Explain a rainbow in one short sentence.']:
    tts._synthesize(text)
rows = []
audio = []


def turn(i, chunks):
    for j, chunk in enumerate(chunks):
        start = time.perf_counter()
        wave, rate = tts._synthesize(chunk[0])
        elapsed = (time.perf_counter() - start) * 1000
        if rate != 24000 or not np.isfinite(wave).all():
            raise ValueError('Invalid audio')
        rows.append([i, j, round(elapsed, 2), *memory()])
        if i >= 0:
            audio.append(wave)
        print(rows[-1], flush=True)


thread = threading.Thread(target=monitor)
thread.start()
try:
    with ThreadPoolExecutor(1) as shared:
        for i, row in enumerate([data[3]] + data):
            if args.same:
                turn(i-1, row['audio'])
            elif args.single:
                shared.submit(turn, i-1, row['audio']).result()
            else:
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(turn, i-1, row['audio']).result()
finally:
    stop.set()
    thread.join()
peak = np.max(samples, axis=0).tolist()
if not args.reference.exists():
    if args.single or args.same or args.no_pattern or args.threads or args.heuristic or args.exact or args.small_workspace:
        raise ValueError('Run the unmodified reference first')
    np.savez(args.reference, *audio)
quality = []
with np.load(args.reference) as ref:
    if len(ref.files) != len(audio):
        raise ValueError('Use separate reference files for standard and long tests')
    for j, wave in enumerate(audio):
        other = ref[f'arr_{j}']
        n = min(len(other), len(wave))
        def spectrum(x):
            frames = x[:n//512*512].reshape(-1, 512)
            return np.abs(np.fft.rfft(frames * np.hanning(512)))
        a, b = spectrum(wave), spectrum(other)
        quality.append([len(wave)-len(other), round(float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))),6),
                        round(float(10*np.log10(np.mean(wave**2)/np.mean(other**2))),4),
                        int(np.sum(np.abs(wave)>1))])
result = dict(before=before, peak=peak, rows=rows, quality=quality,
              first=stats.median(r[2] for r in rows if r[0]>=0 and not r[1]),
              total=sum(r[2] for r in rows if r[0]>=0),
              arena=opts['arena_extend_strategy'], search=opts['cudnn_conv_algo_search'],
              single=args.single, same=args.same, threads=args.threads,
              pattern=not args.no_pattern, small_workspace=args.small_workspace)
print(args.name, peak, result['first'], result['total'], min(q[1] for q in quality))
(root / (args.name+'.json')).write_text(json.dumps(result, indent=2))
