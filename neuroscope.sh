#!/usr/bin/env bash
# Linux, macOS, WSL:  bash neuroscope.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
for python in python3.13 python3.14 python3.12 python3; do
    if command -v "$python" >/dev/null; then
        exec "$python" scripts/launch.py "$@"
    fi
done
echo "Cần Python 3.13: https://www.python.org/downloads/" >&2
exit 1
