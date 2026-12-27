import io, time
from scipy.io import savemat
from records import simulate, upload
from dsp import Config, process, power, spectrum, stft
import psutil
from dsp import cached_process, epochs
from dataclasses import replace
import numpy as np

cache = {}

r = simulate()
buf = io.BytesIO()
buf.name = "bench.set"
savemat(buf, dict(data=r.x, pnts=r.x.shape[1], srate=500, trials=1, nbchan=19))


def apply(c):
    return cached_process(cache, r, c)


def timed(name, fn):
    for step in range(2):
        t = time.perf_counter()
        out = fn()
        print(
            name,
            step + 1,
            round(1000 * (time.perf_counter() - t), 3),
            "ms",
            round(psutil.Process().memory_info().rss / 2**20, 1),
            "MiB",
        )
    return out


timed("Read fixture", lambda: upload([buf], "Raw"))
_, x, fs, _ = timed("DSP (session cache)", lambda: apply(Config()))
timed("Welch + bands 4s", lambda: power(*spectrum(x[:, :1000], fs)))
timed("STFT 60s", lambda: stft(x[0], fs, 2, 0.5))
r = replace(r, x=np.tile(r.x, 10))
_, x, fs, _ = timed("DSP 600s", lambda: apply(Config()))
flags = timed("Epochs 600s", lambda: [ok for t, v, ok in epochs(x, fs, 150)])
assert len(flags) == 299
print("600s", x.shape, fs, len(flags))
timed("STFT 600s", lambda: stft(x[0], fs, 2, 0.5))
