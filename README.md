# Three-bit weights for local Qwen3.5 inference

**Topic** · [qwen35-3bit](https://github.com/topics/qwen35-3bit) · [Research note](studies/0.8B/paper.md) · [PDF](studies/0.8B/paper.pdf) · [4B protocol](studies/4B/protocol.md)

We study a three-bit weight format with a seven-bit tag shared by 16 weights. A tag selects both a scale and a small shift of the reconstruction grid. A Metal kernel consumes the compressed weights directly on Apple silicon.

On the final 65,536-target WikiText-2 sample for Qwen3.5-0.8B, the constant shift scored 22.720 PPL versus 23.010 for Q3_K with calibrated feedback at the same 325,008,064 bytes. Both made 27,318 correct top-1 predictions. The prototype was slower than native MLX four-bit inference.

The [0.8B study](studies/0.8B) includes source code, model manifests, per-window statistics and reproduction commands. The [4B protocol](studies/4B/protocol.md) specifies how we test whether this result transfers. This repository contains no original model weights or dataset texts.

Code is released under [Apache-2.0](LICENSE). Upstream models, libraries and datasets retain their respective licenses.
