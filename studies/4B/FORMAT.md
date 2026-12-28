# Constant-shift encoding for Qwen3.5-4B

The tag `qwen35-3bit` identifies this experiment. This page specifies the payload in the Hugging Face model repository. The binary stores data only. It has no pickle header, executable code, per-tensor padding or GGUF metadata.

## Files and byte order

- `constant.json` lists `[name, format, shape, offset, byte_count]` for each of the 426 text tensors in `constant.bin`. Offsets are absolute from the beginning of the file. The manifest also records a SHA-256 digest and total bytes.
- `qwen-config.json` is an unchanged copy of the upstream configuration under a different name. The loader selects the Qwen3.5 text path only. `tokenizer.json` is unchanged.
- For `raw` tensors, there are either two bytes (BF16) or four bytes (FP32) per scalar. Both are little-endian. The upstream MLX-LM weight sanitization still applies to these stored tensors.
- For `constant` tensors, storage is row-major. The column dimension is divisible by 256. Every 256 contiguous coefficients in one row use exactly 110 bytes. The 201 packed matrices contain 4,200,857,600 weights. The remaining 225 tensors take 9,795,072 bytes.

## Block layout

| Relative bytes | Bits | Content |
|---|---:|---|
| 0 through 13 | 112 | Sixteen unsigned seven-bit tags |
| 14 through 109 | 768 | Sixteen groups of sixteen unsigned three-bit codes |

Number bits within a byte starting at the least significant bit. For a group index `g` from 0 to 15 and position `j` from 0 to 15, the tag begins at bit `7*g` of the header. The code begins at bit `3*j` of the six bytes at offset `14+6*g`. A single whole-block decoder can read both fields as little-endian integers and shift right.

## Decoding rule

Let `h` be the tag, `m = h % 64`, and `q` the code. A zero value of `m` always returns zero. The fixed eight levels are `[-4.125, -2.875, -1.75, -0.8125, 0, 0.875, 1.875, 3.125]`.

| m | Grid position p | Offset u |
|---|---:|---:|
| 1 through 31 | m − 16 | 0 |
| 32 through 47 | m − 40 + 1/3 | +5/16 |
| 48 through 63 | m − 56 − 1/3 | −5/16 |

When the absolute position exceeds 10, replace it by `sign(p) * (10 + 3*(abs(p)-10))`. The center `c` is 50 for the shared embedding and output matrix, 39 for MLP up and down projections and 45 otherwise.

```python
scale = float(np.float16(2.0 ** ((c - 109) / 9 + p / 5)))
if h >= 64:
    scale = -scale
weight = np.float32(scale * (levels[q] + u))
```

The unshifted control uses `u = 0` for all tags. The Metal decoder uses three 128 by 8 FP32 tables. All 16 positions in a group use the same shift. The earlier Walsh experiment uses position-dependent offsets and has a separate implementation.

## Encoder and evidence

[The converter](offset.py) estimates the signed scale from the largest absolute weight in each group. [The candidate search](s7.cpp) tests up to fifteen tags and propagates errors in input order. The search uses input second moments and runs once. Decoding has no calibration dependency.

[The independent audit](audit.py) parses the bit fields with NumPy and compares all reconstructed values with the C++ decoder. [The synthetic tests](test_format.py) also compare Metal matrix-vector products and row lookups, including boundary indices.
