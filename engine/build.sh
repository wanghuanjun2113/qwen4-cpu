#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build
cxx=${CXX:-g++}
flags=(-std=c++17 -O3 -pipe -fno-math-errno -ffp-contract=off -fno-strict-aliasing
       -fopenmp -fPIC -shared -fvisibility=hidden -fno-gnu-unique -mcpu=tsv110+dotprod+fp16fml
       -Wall -Wextra -Werror=return-type)
abi=$( { cat state.hpp; "$cxx" -dumpfullversion; echo "${flags[@]}"; } | sha256sum | cut -d' ' -f1)
if (( $# == 0 )); then set -- resident forward; fi
for src in "$@"; do
    [[ $src = resident || $src = forward ]] || exit 2
    tmp=build/.$src.$$.so
    "$cxx" "${flags[@]}" -DABI="\"$abi\"" "$src.cpp" -o "$tmp"
    digest=$(sha256sum "$tmp" | cut -c1-20)
    mv "$tmp" "build/$src-$digest.so"
    ln -s "$src-$digest.so" "build/.$src.$$"
    mv -Tf "build/.$src.$$" "build/$src.so"
done
