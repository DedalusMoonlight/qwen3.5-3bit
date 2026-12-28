#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 download.py
bash build.sh
python3 -m unittest -v test_format
python3 inputs.py
python3 common.py
python3 evaluate.py ref cal short main
for m in mlx-4-64 gg-q3_K-reg constant gg-q4_K-reg scale; do
    python3 quant.py "$m"
    python3 evaluate.py "$m" short main
done
python3 audit.py
python3 packed.py constant
python3 packed.py mlx-4-64
python3 summarize.py
python3 sensitivity.py
