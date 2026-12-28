"""Fixed decoder tables for the signed scale and optional shift."""

from functools import lru_cache
import numpy as np


def center(name):
    if name.startswith("embed"):
        return 50
    if name.endswith(("down_proj.weight", "up_proj.weight")):
        return 39
    return 45


@lru_cache(None)
def tables(c, mode):
    levels = np.array([-4.125, -2.875, -1.75, -0.8125, 0, 0.875, 1.875, 3.125], "f4")
    t = np.zeros((128, 16, 8), "f4")
    s = np.zeros(128, "f4")
    for h in range(128):
        m = h % 64
        if not m:
            continue
        pos = m - 16 if m < 32 else (m - 40 + 1 / 3 if m < 48 else m - 56 - 1 / 3)
        if abs(pos) > 10:
            pos = np.sign(pos) * (10 + 3 * (abs(pos) - 10))
        s[h] = np.float16(2.0 ** ((c - 109) / 9 + pos / 5)) * (-1 if h >= 64 else 1)
        for j in range(16):
            val = 0.0
            if m >= 32 and mode not in ("scale", "ridge0"):
                r = 1 + (7 * (m - 32) + 3 * (h // 64)) % 15
                if mode == "constant":
                    r = 0
                if mode == "stripe":
                    r = 1
                val = (0.3125 if m < 48 else -0.3125) * (
                    -1 if (r & j).bit_count() % 2 else 1
                )
            t[h, j] = levels + val
    return s, t
