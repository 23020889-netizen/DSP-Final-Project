import numpy as np
from scipy import signal
from records import Problem

BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
EDGES = [0.5, 4, 8, 13, 30, 45]


def spectrum(x, fs):
    if fs < 1 or x.shape[-1] < 2:
        raise Problem("Không đủ dữ liệu để tính phổ.")
    return signal.welch(x, fs, nperseg=min(round(fs * 2), x.shape[-1]))


def integral(f, p, a, b):
    if len(f) < 2 or f[0] > a or f[-1] < b or a >= b:
        return np.full(p.shape[:-1], np.nan)
    inside = (f > a) & (f < b)

    def at(v):
        j = f.searchsorted(v)
        if f[j] == v:
            return p[..., j, None]
        return (
            p[..., j - 1]
            + (p[..., j] - p[..., j - 1]) * (v - f[j - 1]) / (f[j] - f[j - 1])
        )[..., None]

    return np.trapezoid(
        np.concatenate((at(a), p[..., inside], at(b)), axis=-1),
        np.r_[a, f[inside], b],
        axis=-1,
    )


def power(f, p):
    bands = np.array([integral(f, p, a, b) for a, b in zip(EDGES, EDGES[1:])])

    def divide(a, b):
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 1e-12)

    return bands, divide(100 * bands, bands.sum(axis=0)), divide(bands[1], bands[2])


def stft(x, fs, sec, overlap):
    if (
        not 0 <= overlap < 1
        or not np.isfinite(sec)
        or not np.isfinite(fs)
        or min(fs, sec) <= 0
        or x.ndim != 1
    ):
        raise Problem("Kiểm tra cửa sổ STFT, chồng lấp và kênh.")
    n = min(round(fs * sec), len(x))
    if n < 2:
        raise Problem("Không đủ dữ liệu STFT.")
    f, t, p = signal.spectrogram(
        x, fs, window="hann", nperseg=n, noverlap=int(n * overlap)
    )
    return f, t, 10 * np.log10(np.maximum(p, 1e-15))


def errors(ref, x):
    err = np.mean((ref - x) ** 2)
    corr = np.corrcoef(ref, x)[0, 1] if ref.std() * x.std() > 1e-12 else np.nan
    return (
        np.sqrt(err),
        corr,
        10 * np.log10(np.mean(ref**2) / err) if err > 0 and np.any(ref) else np.nan,
    )


def shared_limits(values):
    return [
        max((float(z) for z in band.flat if np.isfinite(z)), default=0.0)
        for band in map(np.concatenate, zip(*values))
    ]


def measurements(x, fs):
    f, p = spectrum(x, fs)
    return (
        float(np.sqrt(np.mean(x * x))),
        float(np.ptp(x)),
        float(integral(f, p, 49, 51)),
    )


def analyze_frame(x, fs, start, end):
    v = x[:, round(start * fs) : round(end * fs)]
    f, p = spectrum(v, fs)
    bands, relative, ratio = power(f, p)
    return v, f, p, bands, relative, ratio
