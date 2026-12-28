#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
clang++ -O3 -ffast-math -std=c++17 -fPIC -shared s7.cpp -o libs7.so
if [ "${1:-}" = "codec" ]; then exit 0; fi
REV=fd36a77cf9f29abaabf0ab43dbd0667110077e15
G=llama.cpp-$REV/ggml
if [ ! -f "$G/src/ggml-quants.c" ]; then
    curl -fL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REV" -o ggml-pinned.tar.gz
    tar -xzf ggml-pinned.tar.gz "llama.cpp-$REV/ggml" "llama.cpp-$REV/LICENSE"
fi
clang -std=gnu11 -O3 -fPIC -shared -I"$G/include" -I"$G/src" -I"$G/src/ggml-cpu" -o quants.so "$G/src/ggml-quants.c" support.c -lm

