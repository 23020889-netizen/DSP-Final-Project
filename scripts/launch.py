"""
Install NeuroScope on first use, start it and open the browser. Needs only the standard library.

    python scripts/launch.py                  # used by NeuroScope.bat and neuroscope.sh
    python scripts/launch.py --install-only
    python scripts/launch.py --pypi-torch     # when download.pytorch.org is blocked
"""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen
import venv
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-app"
TORCH_CPU = "https://download.pytorch.org/whl/cpu/torch/"


def requirements(pypi_torch):
    """
    Pins of requirements.lock. The "+cpu" build of PyTorch only exists on download.pytorch.org and is
    needed on Linux, where the PyPI wheel brings several GB of CUDA. On Windows and macOS the PyPI
    wheel is already the CPU build.
    """
    text = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    if pypi_torch:
        lines = [v for v in text.splitlines() if not v.startswith("--find-links")]
        text = "\n".join(lines).replace("+cpu", "") + "\n"
    return text


def check_torch_host():
    """Fail at once: pip would retry this page for every single package first."""
    try:
        urlopen(TORCH_CPU, timeout=15).close()
    except HTTPError:
        pass  # the host answers, so let pip decide
    except OSError as e:
        raise SystemExit(
            "Không kết nối được download.pytorch.org. Kiểm tra mạng, hoặc chạy lại với --pypi-torch "
            "để lấy PyTorch từ PyPI (tải thêm vài GB)."
        ) from e


def install(text):
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = ENV / "installed.sha256"
    digest = hashlib.sha256(text.encode()).hexdigest()
    if python.is_file() and stamp.is_file() and stamp.read_text() == digest:
        return python
    print(
        "Đang cài thư viện vào .venv-app. Lần đầu cần Internet và vài phút.", flush=True
    )
    if TORCH_CPU in text:
        check_torch_host()
    if not python.is_file():
        venv.create(ENV, with_pip=True)
    pins = ENV / "requirements.txt"
    pins.write_text(text, encoding="utf-8")
    subprocess.run(
        [python, "-m", "pip", "install", "--disable-pip-version-check", "-r", pins],
        check=True,
    )
    stamp.write_text(digest)
    return python


def free_port(first):
    for port in range(first, first + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)):
                return port
    raise SystemExit(f"Các cổng {first}–{first + 19} đều bận.")


def open_when_ready(url):
    for _ in range(120):
        try:
            with urlopen(url + "/_stcore/health", timeout=2):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.5)


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    ask = argparse.ArgumentParser(description="Cài đặt và mở NeuroScope")
    ask.add_argument("--port", type=int, default=8501)
    ask.add_argument("--install-only", action="store_true", help="chỉ cài thư viện")
    ask.add_argument(
        "--no-browser", action="store_true", help="không tự mở trình duyệt"
    )
    ask.add_argument("--pypi-torch", action="store_true", help="lấy PyTorch từ PyPI")
    args = ask.parse_args()
    if sys.version_info < (3, 12):
        raise SystemExit(
            f"Cần Python 3.12 trở lên, nên dùng 3.13. Đang chạy {platform.python_version()}."
        )
    try:
        python = install(requirements(args.pypi_torch or platform.system() != "Linux"))
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            "Cài thư viện không thành công. Xem lỗi của pip ở trên, kiểm tra mạng rồi chạy lại."
        ) from e
    if args.install_only:
        return
    port = free_port(args.port)
    url = f"http://localhost:{port}"
    print(f"NeuroScope chạy tại {url} · Nhấn Ctrl+C để dừng.", flush=True)
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    command = [
        python,
        "-m",
        "streamlit",
        "run",
        "scripts/app.py",
        "--server.port",
        str(port),
    ]
    try:
        # The theme and the loopback address come from .streamlit/config.toml in ROOT.
        raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
