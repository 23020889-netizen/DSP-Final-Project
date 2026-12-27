set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-$PWD/.venv/browsers} MPLCONFIGDIR=/tmp/eeg-mpl PORT=${PORT:-8504}
mkdir -p evidence
python -m streamlit run scripts/app.py --server.port "$PORT" >"evidence/$1-server.log" 2>&1 &
export SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
sleep 2
python -u "scripts/$1.py" | tee "evidence/$1.log"
