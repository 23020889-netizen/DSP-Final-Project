import os, tempfile, csv, json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.io import loadmat

PROJECT_DIR = Path(__file__).resolve().parents[1]
ROOT = Path(
    os.getenv("DSP_DATA_DIR", os.getenv("EEG_DATA", str(PROJECT_DIR / "Data")))
).expanduser()
CHANNELS = "Fp1 Fp2 F7 F3 Fz F4 F8 T3 C3 Cz C4 T4 T5 P3 Pz P4 T6 O1 O2".split()


class Problem(ValueError):
    pass


@dataclass
class Record:
    x: np.ndarray  # microvolts
    fs: float
    names: list
    source: str
    uid: str = ""

    @property
    def sec(self):
        return self.x.shape[1] / self.fs

    def __post_init__(self):
        if self.source not in ("Raw", "Derivatives", "Mô phỏng"):
            raise Problem("Nguồn không hợp lệ.")
        if self.x.dtype.kind not in "fiu":
            raise Problem("Cần tín hiệu số thực.")
        self.x = np.asarray(self.x, dtype=float)
        self.names = list(self.names)
        if (
            self.x.ndim != 2
            or not self.x.size
            or self.x.shape[0] != len(self.names)
            or not np.isfinite(self.fs)
            or self.fs <= 0
            or not np.isfinite(self.x).all()
        ):
            raise Problem("Sai kích thước, tần số hoặc có NaN/Inf.")
        if len(set(n.casefold() for n in self.names)) != len(self.names) or not all(
            self.names
        ):
            raise Problem("Tên kênh trùng hoặc trống.")
        self.flat = [n for n, v in zip(self.names, np.ptp(self.x, axis=1)) if v < 1e-8]
        self.missing = sorted(set(CHANNELS) - set(self.names))
        self.bounds = (self.x.min(), self.x.max())
        self.token = object()
        self.x.setflags(write=False)


def simulate(seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(30000) / 500
    i = np.arange(19)[:, None]

    def wave(f):
        return np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28, (19, 1)))

    x = (
        (7 - i * 0.22) * wave(6)
        + (6 + i * 0.46) * wave(10) * (1 + 0.45 * wave(0.37))
        + (2 + i * 0.13) * wave(20)
        + rng.normal(0, 3, (19, len(t)))
        + 4 * wave(0.24)
    )
    return Record(x, 500.0, CHANNELS, "Mô phỏng", str(seed))


def datasets(root=ROOT):
    out = {}
    for p in root.rglob("*.set"):
        parts = p.relative_to(root).parts
        ids = [s for s in parts[:-1] if s.startswith("sub-")]
        if ids and p.name.startswith(ids[0] + "_"):
            kind = "Derivatives" if "derivatives" in parts else "Raw"
            out.setdefault((ids[0], kind), []).append(p)
    return out


def metadata(root=ROOT):
    try:
        levels = json.loads((root / "participants.json").read_text())["Group"]["Levels"]
        if not all(
            k in levels[c].lower()
            or (c == "C" and levels[c].strip().lower() == "healthy group")
            for c, k in zip("AFC", ["alzheimer", "frontotemporal", "control"])
        ):
            return {}
        with (root / "participants.tsv").open(encoding="utf-8-sig") as f:
            return {
                r["participant_id"]: (
                    {"A": "AD", "F": "FTD", "C": "CN"}[r["Group"]],
                    r.get("MMSE", ""),
                )
                for r in csv.DictReader(f, delimiter="\t")
            }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def basename(name):
    if (
        not isinstance(name, str)
        or not name
        or any(c in name for c in "/\\:\0")
        or name in (".", "..")
    ):
        raise Problem("Tên tệp hoặc tham chiếu không an toàn.")
    return name


def read_set(path, source="Raw", uid=""):
    try:
        d = loadmat(path, simplify_cells=True)
        d = d.get("EEG", d)
        n, m = int(d["nbchan"]), int(d["pnts"])
        if n != d["nbchan"] or m != d["pnts"]:
            raise Problem("Số kênh và số mẫu phải nguyên.")

        def check_unit(value):
            if str(value).strip().replace("µ", "u").replace("μ", "u").lower() not in (
                "uv",
                "microvolt",
                "microvolts",
            ):
                raise Problem("Đơn vị EEGLAB phải là µV.")

        check_unit(d.get("units", d.get("unit", "uV")))
        if d.get("trials", 1) != 1 or min(n, m) < 1:
            raise Problem("Cần EEG liên tục, không rỗng.")
        loc = d.get("chanlocs", [])
        names = (
            [
                str(a["labels"]).strip()
                for a in ([loc] if isinstance(loc, dict) else loc)
            ]
            if np.size(loc)
            else [f"EEG{i+1}" for i in range(n)]
        )
        for channel in ([loc] if isinstance(loc, dict) else loc):
            if "units" in channel:
                check_unit(channel["units"])
        x = d["data"]
        if not isinstance(x, str) and np.asarray(x).dtype.kind not in "fiu":
            raise Problem("EEG phải là mảng số thực.")
        if isinstance(x, str):
            p = path.parent / basename(x)
            if (
                p.suffix.lower() != ".fdt"
                or p.is_symlink()
                or not p.is_file()
                or p.stat().st_size != 4 * n * m
            ):
                raise Problem("Thiếu .fdt đúng tên hoặc sai kích thước.")
            x = np.fromfile(p, dtype="<f4").reshape(m, n).T
        x = np.atleast_2d(np.asarray(x, float))
        if x.shape != (n, m):
            raise Problem("Số mẫu không khớp.")
        return Record(x, float(d["srate"]), names, source, uid)
    except Problem:
        raise
    except Exception as e:
        raise Problem(
            "Không đọc được .set. Cần EEGLAB MAT v5 liên tục, đơn vị µV."
        ) from e


def upload(files, source):
    try:
        return _upload(files, source)
    except OSError as e:
        raise Problem("Không thể lưu tệp tạm.") from e


def _upload(files, source):
    with tempfile.TemporaryDirectory() as directory:
        paths = []
        for f in files:
            p = Path(directory) / basename(f.name)
            if p.exists() or p.suffix.lower() not in [".set", ".fdt"]:
                raise Problem("Tệp trùng hoặc sai loại.")
            p.write_bytes(f.getvalue())
            if p.suffix.lower() == ".set":
                paths.append(p)
        if len(paths) != 1:
            raise Problem("Chọn đúng một .set cùng .fdt nếu có.")
        return read_set(paths[0], source)


def montage(r):
    if hasattr(r, "_info"):
        return r._info
    r._info = _make_montage(r)
    return r._info


def _make_montage(r):
    import mne

    mont = mne.channels.make_standard_montage("colin27_1020")
    if len(r.names) < 4 or not set(r.names) <= set(mont.ch_names):
        return None
    info = mne.create_info(r.names, r.fs, "eeg")
    info.set_montage(mont)
    pts = np.array([c["loc"][:2] for c in info["chs"]])
    return info if len(np.unique(pts, axis=0)) == len(pts) else None
