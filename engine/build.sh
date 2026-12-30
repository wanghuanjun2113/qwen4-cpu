#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -z ${PYTHON:-} && -x .venv/bin/python ]]; then export PYTHON="$PWD/.venv/bin/python"; fi
exec "${PYTHON:-python3}" -B build_native.py "$@"
