# Three-bit weights for local Qwen3.5 inference

We compressed the text weights of Qwen3.5-0.8B to 325.0 MB without retraining. A seven-bit tag controls the scale and the rounding grid for 16 weights. In a follow-up on 65,536 held-out targets, a constant shift of that grid reduced perplexity by 1.26% against a strengthened Q3_K encoder at exactly the same size. Top-1 accuracy was tied.

Our initial design varied the shift by position using Walsh signs. It used 23.5% fewer weight bytes than MLX four-bit affine quantization and reduced perplexity by 5.4% and 7.3% on two WikiText-2 samples. Its advantage over the strengthened Q3_K was inconclusive. The two custom Metal decoders ran at 119–121 cached steps per second, versus 212 for MLX four-bit.

### Prediction quality at each storage budget

| Weight format | MB | PPL 128 | PPL 512 | Top-1 512 |
|:---|---:|---:|---:|---:|
| Original weights | 1,504.8 | 33.55 | 20.13 | 44.13% |
| MLX 4-bit | 424.8 | 38.60 | 24.16 | 41.66% |
| Q4_K  +  importance | 424.8 | 35.70 | 21.28 | 43.59% |
| Q4_K  +  feedback | 424.8 | 34.82 | 20.91 | 43.69% |
| Q3_K  +  importance | 325.0 | 42.65 | 26.53 | 40.58% |
| IQ3_S  +  importance | 325.0 | 40.09 | 24.16 | 41.37% |
| IQ3_S  +  feedback | 325.0 | 39.53 | 23.19 | 42.46% |
| Q3_K  +  feedback | 325.0 | 36.86 | 22.52 | 42.68% |
| Walsh 3-bit (primary) | 325.0 | 36.51 | 22.40 | 42.51% |
| Constant shift 3-bit | 325.0 | 36.21 | 22.16 | 42.65% |

Table 1. Lower perplexity (PPL) and higher top-1 accuracy are better. Compare methods within columns. The samples use different files and context lengths. Feedback rows use importance weights, blockwise error compensation and extra diagonal damping. MB denotes one million bytes.

### What the result supports

Both proposed variants saved 99.8 MB relative to the four-bit formats. Q4_K with feedback retained better prediction quality at that higher budget. At 325 MB, we saw clear gains over IQ3_S and the simpler Q3_K encoder. The follow-up on page 4 tests whether the constant shift also beats Q3_K with feedback.

Scope. One checkpoint, English text and a single laptop. These experiments measure token prediction and short cached inference. They do not establish a general ranking of quantization methods.

## How the weights are encoded

The decoder reconstructs a weight from a three-bit code, its position within a group of 16 and a shared seven-bit tag. The tag selects a signed scale and optionally shifts the eight reconstruction levels. This reuses the scale field for a second decision without increasing the bit count.

Figure 1. Each 256-weight block uses 110 bytes, or 3.4375 bits per weight. Sixteen seven-bit tags occupy 14 bytes. Sixteen groups of codes use six bytes each. The decoder builds three lookup tables from fixed constants.

### Reconstructing one coefficient

`w(j) = s(h) × [a(q) + δ(h, j)]` with q in 0…7, h in 0…127 and j in 0…15.

The eight levels a are −4.125, −2.875, −1.75, −0.8125, 0, 0.875, 1.875 and 3.125. The high bit of h selects the sign. The other six bits select a log-spaced magnitude, with a denser grid near the center and wider tails. The embedding, up/down projections and remaining matrices use different fixed scale centers.

For 32 of the 64 magnitude indices, δ is zero. For the others, it is ±5/16 times an entry in a 16-point Walsh row. The tag determines both the row and its sign. We found that 59.1% of the 46,956,544 groups used a shifted grid. A second bit reader matched the C++ reconstruction for every encoded weight.

For a shifted tag, let m be the low six bits and b the high bit. The Walsh row is r = 1 + ((7(m − 32) + 3b) mod 15). Odd parity of the bitwise AND of r and position j reverses the sign. The base shift is positive for m = 32…47 and negative for m = 48…63. The simpler variant fixes r at zero, making the shift identical across each group.

### Choosing the tag without retraining

We collected input second moments G = XᵀX / N at 97 locations using 4,096 calibration inputs. We added 2% of the mean diagonal to each diagonal entry, with a small floor, then multiplied that diagonal by 1.15. An upper-triangular factor U satisfying G_reg = UUᵀ lets the encoder compensate for earlier rounding errors using input correlations.

For each group, the encoder tests up to 15 nearby tags around a scale estimated from the largest absolute weight. It rounds one coefficient at a time, correcting later targets within the group. It keeps the tag with the smallest weighted squared residual and carries errors into the next group. Search and factorization run once during conversion. Only table lookup and accumulation remain during inference.

The simpler constant-shift variant also omits the extra 1.15 multiplier. We therefore compare it with a scale-only encoder that uses the same damping and candidate search. No gradient updates are involved in either case.

Related work. GPTQ uses second-order error compensation [5]. AAAC encodes a codebook choice in a scale bit [6], and SHq uses a signed scale to reflect an asymmetric grid [7]. SeedLM reconstructs blocks from pseudorandom bases [10]. Our experiment couples a seven-bit scale index to a position-dependent shift. We make no priority claim for the broader idea.

## Two checks of the primary format

We used the official Qwen3.5-0.8B checkpoint and tokenizer [1]. The text path contains 752,393,024 parameters across 24 layers and a tied embedding and output matrix. We packed all 151 matrices with both dimensions at least 256, including the shared vocabulary matrix. Smaller tensors kept their original precision. The resulting 325,008,064 bytes equal 3.456 bits per text parameter. This count excludes the vision and multi-token prediction modules, tensor manifest, tokenizer and runtime state.

### Selection and held-out text

We split the preprocessed WikiText-2 test file [2] into non-overlapping 129-token windows. Each window starts with empty state and supplies 128 next-token targets. A seeded shuffle assigned groups of four adjacent windows to calibration, development and evaluation. Calibration and evaluation thus share a source file. Development, two exploratory samples and 64 TinyStories excerpts [3] informed selection.

We chose the Walsh variant with extra damping before scoring the remaining 16,384 targets. We then repeated the comparison on a different file, WikiText-2 validation, using 128 random non-overlapping windows of 513 tokens each, or 65,536 targets. We kept literal unknown-token markers and added no special tokens. Perplexity is the exponential of the pooled mean negative log likelihood.

### How large was the difference?

| Comparator | 128 targets per window | 512 targets per window |
|:---|---:|---:|
| IQ3_S + feedback | −7.64% [−8.93, −6.34] | −3.38% [−4.12, −2.64] |
| Q3_K + feedback | −0.95% [−2.06, +0.16] | −0.53% [−1.19, +0.13] |
| MLX 4-bit | −5.40% [−6.67, −4.18] | −7.25% [−8.05, −6.45] |
| Q4_K + feedback | +4.86% [+3.79, +5.92] | +7.15% [+6.51, +7.82] |
| Without offsets | −0.45% [−1.34, +0.48] | −0.23% [−0.81, +0.37] |

Figure 2. Relative PPL change for the Walsh variant against each comparator. Navy shows the short sample and teal the longer one. Lines show pointwise 95% intervals from 10,000 paired bootstrap draws over 32 four-window groups or 128 individual long windows. Intervals omit model-selection uncertainty and multiple-testing corrections.

### What the controls isolate

At fixed damping, removing the offsets changed PPL from 36.51 to 36.68 and from 22.40 to 22.46. Both paired intervals include zero. Our ggml controls [4] use the same matrices and calibration inputs. They compensate errors between 256-weight blocks, while our encoder also works within each group. MLX uses native affine groups of 64 with FP16 scales and biases [9]. These tests compare full encoders with uniform matrix policies. Production GGUF files often mix precisions.

Quality runs reconstructed dense FP32 weights in MLX. The reference agreed with MLX-LM [8] on all 640 top predictions across two input windows. Maximum absolute logit difference was below 0.00006. Both implementations use the MLX-LM gated delta operation.

## A simpler shift and a laptop test

The constant shift gave lower PPL than the Walsh variant on both initial WikiText samples. Because we saw those results before choosing it, we froze the simpler encoder and evaluated it on the next 128 unused validation windows. This follow-up adds 65,536 next-token targets. The two samples come from the same validation file and may share articles.

| Follow-up | PPL | Top-1 | Constant shift vs. row (95% CI) |
|:---|---:|---:|---:|
| Constant shift | 22.720 | 41.68% | Reference |
| Q3_K + feedback | 23.010 | 41.68% | −1.26% [−1.91, −0.63] |
| Scale only | 23.041 | 41.52% | −1.39% [−2.04, −0.75] |
| Walsh shift | 22.839 | 41.55% | −0.52% [−1.09, +0.05] |
| MLX 4-bit | 24.621 | 40.55% | −7.72% [−8.56, −6.87] |

Table 2. Negative percentages favor the constant shift. The main follow-up comparator was Q3_K with feedback. Intervals use 10,000 paired window resamples. Scale only removes the shift at matched damping.

The constant shift beat Q3_K with feedback in 78 of 128 windows. Both predicted exactly 27,318 tokens correctly. At matched damping, adding the constant shift reduced PPL by 1.39% relative to scale only. This isolates a benefit from shifting the grid on this sample.

### What fits in memory

| Packed decoder | File MB | Active MB | Peak MB | Steps/s |
|:---|---:|---:|---:|---:|
| MLX 3-bit | 330.9 | 333.0 | 441.9 | 228.9 |
| MLX 4-bit | 424.8 | 427.0 | 535.8 | 212.3 |
| Walsh shift | 325.0 | 328.3 | 377.9 | 119.4 |
| Constant shift | 325.0 | 328.3 | 377.7 | 120.8 |

Table 3. Median throughput over five trials per format on one Apple M4 Pro, macOS 26.2. Each trial used one stream, 16 warm-up steps and 64 synchronized cached steps with fixed input tokens. We timed logits only. Active memory was measured after loading. Peak is the largest timed MLX allocation total, excluding cached free buffers. Neither figure measures process RSS.

The Metal kernel reads codes and tags inside each matrix-vector product. It never expands a full weight matrix. Both custom decoders matched all 32 top predictions in a separate check against their reconstructed weights. Saving roughly 99 MB of active memory could help if weights limit deployment. The slower decoder and the unmeasured cost of long contexts limit that conclusion.

### Sources and reproduction

1. [Qwen team. Qwen3.5-0.8B model card and files.](https://huggingface.co/Qwen/Qwen3.5-0.8B)
2. [PyTorch examples. WikiText-2 test and validation.](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2)
3. [Eldan and Li. TinyStories validation data.](https://huggingface.co/datasets/roneneldan/TinyStories)
4. [ggml. Quantization code at fd36a77c.](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-quants.c)
5. [Frantar et al. GPTQ. arXiv 2210.17323.](https://arxiv.org/abs/2210.17323)
6. [IslamBouli and Jin. AAAC. arXiv 2605.08692.](https://arxiv.org/abs/2605.08692)
7. [Helcig et al. SHq. arXiv 2611.02966.](https://arxiv.org/abs/2611.02966)
8. [MLX team. MLX-LM 0.32.2, Qwen3.5 model.](https://github.com/ml-explore/mlx-lm)
9. [MLX 0.33.0. Affine quantization API.](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)
10. [Shafipour et al. SeedLM. arXiv 2410.10714.](https://arxiv.org/abs/2410.10714)

The accompanying archive contains the converter, Metal kernels, prompt example, sample indices and per-window scores. Run summarize.py with NumPy to regenerate the tables of quality estimates and paired intervals.

