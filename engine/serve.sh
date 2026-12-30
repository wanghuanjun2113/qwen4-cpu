#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -z ${PYTHON:-} && -x .venv/bin/python ]]; then export PYTHON="$PWD/.venv/bin/python"; fi
export GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-100000}
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} != --help && ${1:-} != -h ]]; then
    ./build.sh --ensure >&2
fi
exec "${PYTHON:-python3}" -u server.py "$@"
