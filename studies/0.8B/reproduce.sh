#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 fetch.py
bash build.sh
python3 common.py
python3 crosscheck.py
python3 evaluate.py ref cal dev wikiA wikiB stories
python3 quant.py gg-q3_K-im gg-q4_K-im gg-q3_K gg-iq3_s-im gg-q3_K-fb gg-iq3_s-fb walsh scale ridge constant stripe ridge0 gg-q3_K-reg gg-iq3_s-reg gg-q4_K-reg
python3 quant.py mlx-3-64 mlx-4-64
python3 evaluate.py gg-q3_K-im,gg-iq3_s-im,gg-q3_K-fb,gg-iq3_s-fb,mlx-3-64,mlx-4-64,gg-q4_K-im,walsh,scale,ridge,ridge0,constant,stripe,gg-q3_K,gg-q3_K-reg,gg-iq3_s-reg,gg-q4_K-reg dev wikiA wikiB stories
python3 evaluate.py ref,gg-q3_K-im,gg-iq3_s-im,gg-q3_K-fb,gg-iq3_s-fb,mlx-3-64,mlx-4-64,gg-q4_K-im,walsh,scale,ridge,ridge0,constant,stripe,gg-q3_K,gg-q3_K-reg,gg-iq3_s-reg,gg-q4_K-reg wikiC wikiD
python3 packed.py mlx-4-64
python3 packed.py ridge
python3 packed.py mlx-3-64
python3 crosslong.py
python3 long.py
python3 packed.py constant
python3 followup.py
python3 summarize.py
python3 check_codec.py

