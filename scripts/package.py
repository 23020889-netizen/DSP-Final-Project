"""
Build dist/NeuroScope-demo.zip: unzip, run NeuroScope.bat (Windows) or neuroscope.sh, done.

    python scripts/package.py               # app, checkpoints and saved results
    python scripts/package.py --sample      # plus one public recording from Data/ (ds004504, CC0)
"""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "sub-010"
FILES = [
    "NeuroScope.bat",
    "neuroscope.sh",
    "requirements.lock",
    ".streamlit/config.toml",
    "scripts/theme.css",
    "scripts/research.sha256",
    "docs/NEUROSCOPE.md",
    "docs/DEMO.md",
    "docs/INTEGRATION.md",
]
DEVELOPMENT = ("check_", "benchmark", "browser", "package")


def sample_files(data):
    task = f"{SAMPLE}/eeg/{SAMPLE}_task-eyesclosed_eeg.set"
    names = ["participants.json", "participants.tsv", task, "derivatives/" + task]
    missing = [n for n in names if not (data / n).is_file()]
    if missing:
        raise SystemExit(
            f"Thiếu trong {data}: {', '.join(missing)}. Xem docs/NEUROSCOPE.md để tải mẫu."
        )
    return {f"Data/{n}": data / n for n in names}


def contents():
    """Archive name -> file. Everything listed must exist, nothing else is swept in."""
    hashes = dict(
        reversed(line.split())
        for line in (ROOT / "scripts/research.sha256").read_text().splitlines()
    )
    for name, digest in hashes.items():
        content = (ROOT / name).read_bytes()
        if name.endswith((".csv", ".json")):
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise SystemExit(f"{name} khác bản ghi trong scripts/research.sha256.")
    code = [
        p for p in (ROOT / "scripts").glob("*.py") if not p.name.startswith(DEVELOPMENT)
    ]
    code += (ROOT / "src").glob("*.py")
    names = [*FILES, *hashes, *(p.relative_to(ROOT).as_posix() for p in code)]
    return {name: ROOT / name for name in sorted(names)}


def build(target, files):
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for name, path in files.items():
            content = path.read_bytes()
            if path.suffix in (".bat", ".sh"):
                content = content.replace(b"\r\n", b"\n")
                if path.suffix == ".bat":
                    content = content.replace(b"\n", b"\r\n")
            info = ZipInfo.from_file(path, "NeuroScope/" + name)
            info.compress_type = ZIP_DEFLATED
            info.external_attr = (0o755 if path.suffix == ".sh" else 0o644) << 16
            archive.writestr(info, content)
    return target


def main():
    ask = argparse.ArgumentParser(description="Đóng gói NeuroScope")
    ask.add_argument(
        "--sample", action="store_true", help=f"kèm EEG công khai {SAMPLE}"
    )
    ask.add_argument(
        "--data", type=Path, default=ROOT / "Data", help="thư mục ds004504"
    )
    ask.add_argument("--output", type=Path, default=ROOT / "dist/NeuroScope-demo.zip")
    args = ask.parse_args()
    files = contents()
    if args.sample:
        files.update(sample_files(args.data))
    path = build(args.output, files)
    print(f"{path} · {len(files)} tệp · {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
