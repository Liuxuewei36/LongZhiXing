#!/usr/bin/env sh
# macOS / Linux: execute from any working directory, including paths with spaces.
set -eu
TRAFFIC_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$TRAFFIC_ROOT"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
if [ ! -x .venv/bin/python ]; then
    TRAFFIC_PYTHON=${TRAFFIC_PYTHON:-python3}
    "$TRAFFIC_PYTHON" -m venv .venv
fi
.venv/bin/python -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), "Please use Python 3.10-3.12 (3.11 recommended)"'
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    .venv/bin/python -m ensurepip --upgrade
fi
.venv/bin/python -m pip install -r requirements.txt
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.headless true "$@"
