#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-100000}
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" -u server.py "$@"
