#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install --only-binary=:all: numpy==2.3.5
# Load just the core model modules, without the optional MLX-LM server and CLI stacks.
python3 -m pip install --only-binary=:all: --no-deps --target vendor mlx==0.33.0 mlx-metal==0.33.0 mlx-lm==0.32.2 tokenizers==1.0.1
