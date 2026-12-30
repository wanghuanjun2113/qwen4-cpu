#!/usr/bin/env bash
# Run the deterministic, model-free tests on ASIMDDP + FP16FML hosts.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
work=$(mktemp -d build/test.XXXXXXXX)
trap 'rm -f "$work"/*.o "$work"/*.bin; rmdir "$work"' EXIT
cxx=${CXX:-g++}
flags=(-O3 -std=c++17 -mcpu=tsv110+dotprod+fp16fml -pipe -fopenmp -ffp-contract=off
       -fno-strict-aliasing -fno-math-errno -DABI='"test"')
"$cxx" "${flags[@]}" -c resident.cpp -o "$work/resident.o"
for t in activation grid verify_kernel panel verify_state verify_routes sparse; do
    case "$t" in
        verify_state|verify_routes|sparse) extra=("$work/resident.o");;
        *) extra=();;
    esac
    "$cxx" "${flags[@]}" "tests/$t.cpp" "${extra[@]}" -o "$work/$t.bin" &
    jobs+=("$!")
done
for job in "${jobs[@]}"; do wait "$job"; done
for t in activation grid verify_kernel panel verify_state verify_routes sparse; do "$work/$t.bin"; done
python3 -B tests/test_prefix.py
