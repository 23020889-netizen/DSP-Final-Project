from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from scipy import signal
from records import Problem
from bridge import TeamConfig, team_process

from spectral import BANDS, EDGES, spectrum, integral, power, stft, errors


@dataclass(frozen=True)
class Config:
    notch: float = 50
    q: float = 30
    low: float = 0.5
    high: float = 45
    order: int = 4
    car: bool = True
    rate: int = 250
    limit: float = 150
    noise: str = "Không"
    amp: float = 30
    seed: int = 42
    onset: float = 1


OFF = Config(notch=0, low=0, high=0, car=False, rate=0, limit=0)


def filters(c, fs):
    if (
        not all(
            isinstance(v, (int, float, np.number)) and np.isfinite(v) and v >= 0
            for v in (
                fs,
                c.notch,
                c.q,
                c.low,
                c.high,
                c.order,
                c.rate,
                c.limit,
                c.amp,
                c.onset,
                c.seed,
            )
        )
        or fs <= 0
    ):
        raise Problem("Thông số phải hữu hạn, không âm và fs phải dương.")
    if (
        not isinstance(c.seed, int)
        or not isinstance(c.order, int)
        or c.noise not in ("Không", "50 Hz", "Gaussian", "Trôi nền", "Chớp mắt")
    ):
        raise Problem("Kiểm tra seed, bậc lọc và loại nhiễu.")
    parts = []
    if c.notch:
        if not 0 < c.notch < fs / 2 or c.q <= 0:
            raise Problem("Notch phải dưới Nyquist và Q phải dương.")
        parts.append(signal.tf2sos(*signal.iirnotch(c.notch, c.q, fs)))
    if c.low or c.high:
        if not 0 < c.low < c.high < fs / 2 or not 1 <= c.order <= 10:
            raise Problem("Cần 0 < f thấp < f cao < fs/2, bậc từ 1 đến 10.")
        parts.append(
            signal.butter(c.order, [c.low, c.high], fs=fs, btype="band", output="sos")
        )
    return np.vstack(parts) if parts else None


def resample(x, fs, rate):
    if not np.isfinite(rate) or rate < 0 or not np.isfinite(fs) or fs <= 0:
        raise Problem("Tần số lấy mẫu không hợp lệ.")
    if not rate or fs == rate:
        return x
    if rate * x.shape[-1] / fs * int(np.prod(x.shape[:-1])) > 80000000:
        raise Problem("Quá nhiều mẫu sau lấy mẫu lại. Hãy giảm tần số đích.")
    ratio = Fraction(rate / fs).limit_denominator(10000)
    if (
        not np.isclose(fs * float(ratio), rate, rtol=1e-9)
        or max(ratio.numerator, ratio.denominator) > 10000
    ):
        raise Problem("Tỷ lệ lấy mẫu không hỗ trợ.")
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)


def process(x, fs, c):
    sos = filters(c, fs)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or np.iscomplexobj(x):
        raise Problem("Cần ma trận EEG thực hữu hạn.")
    if c.car and len(x) < 2:
        raise Problem("CAR cần ít nhất hai kênh.")
    t = np.arange(x.shape[1]) / fs if c.noise != "Không" else None
    if c.noise == "50 Hz" and fs <= 100:
        raise Problem("Không đủ fs cho nhiễu 50 Hz.")
    if c.noise == "Chớp mắt" and c.onset > t[-1]:
        raise Problem("Xung nằm ngoài bản ghi.")
    z = x
    if c.noise != "Không":
        v = {
            "50 Hz": lambda: np.sin(100 * np.pi * t),
            "Gaussian": lambda: np.random.default_rng(c.seed).normal(size=x.shape),
            "Trôi nền": lambda: np.sin(0.4 * np.pi * t),
            "Chớp mắt": lambda: np.exp(-0.5 * ((t - c.onset) / 0.09) ** 2),
        }[c.noise]()
        z = x + c.amp * v
    y = z
    if sos is not None:
        try:
            y = signal.sosfiltfilt(sos, z, axis=-1)
        except ValueError as e:
            raise Problem("Bản ghi quá ngắn để lọc hai chiều.") from e
    if c.car:
        y = y - y.mean(axis=0)
    y = resample(y, fs, c.rate)
    if not np.isfinite(y).all():
        raise Problem("Đầu ra DSP không hữu hạn.")
    return z, y, c.rate or fs, sos


def epochs(x, fs, limit):
    if (
        fs <= 0
        or not np.isfinite(fs)
        or not np.isfinite(limit)
        or limit < 0
        or x.ndim != 2
    ):
        raise Problem("Kiểm tra fs, ngưỡng và hình dạng EEG.")
    for i in range(0, int(x.shape[1] / fs) - 3, 2):
        frame = x[:, round(i * fs) : round((i + 4) * fs)]
        yield i, frame, not limit or np.ptp(frame, axis=-1).max() <= limit


def cached_process(cache, r, c):
    """Session-owned cache. Keep two recordings for A/B without sharing uploads."""
    key = (r.token, c, "dsp2")
    if key not in cache:
        from research import GroupDSP, pipeline

        if isinstance(c, GroupDSP):
            value = pipeline(r, c)
        elif isinstance(c, TeamConfig):
            value = team_process(r, c)
        else:
            value = process(r.x, r.fs, c)
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))
        cache[key] = value
    return cache[key]
