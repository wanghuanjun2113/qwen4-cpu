#!/usr/bin/env bash
# Install into a project-local venv. Never change the host package manager.
set -euo pipefail
cd "$(dirname "$0")/engine"
python=${PYTHON:-python3}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: ./install.sh [--force | --check] [--kernel auto|sdot|neon|avx2|portable]'
    echo 'PYTHON selects the Python 3.10+ interpreter; CXX selects the C++17 compiler.'
    exit 0
fi
"$python" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else "Python >= 3.10 required")'
check=false
for arg in "$@"; do
    case $arg in
        --check) check=true ;;
        --force|--kernel|--kernel=*|auto|sdot|neon|avx2|portable) ;;
        *) echo "Unsupported installer argument: $arg" >&2; exit 2 ;;
    esac
done
venv=$PWD/.venv
if ! "$venv/bin/python" -c 'import sys; assert sys.version_info >= (3,10)' 2>/dev/null; then
    if "$check"; then echo 'Missing or incompatible engine/.venv' >&2; exit 1; fi
    "$python" -m venv "$venv"
fi
export PYTHON="$venv/bin/python" PYTHONDONTWRITEBYTECODE=1
if ! "$PYTHON" - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    for line in Path("requirements.txt").read_text().splitlines():
        name, wanted = line.split("==")
        if version(name) != wanted:
            raise SystemExit(1)
    import tiktoken
except (PackageNotFoundError, ImportError):
    raise SystemExit(1)
PY
then
    if "$check"; then echo 'Python dependencies need installation' >&2; exit 1; fi
    "$PYTHON" -m pip install --disable-pip-version-check -r requirements.txt
fi
"$PYTHON" -c 'import tiktoken'
./build.sh "$@"
echo 'Ready. Start with ./engine/serve.sh --model /path/to/Qwen4-35B-A3B'
