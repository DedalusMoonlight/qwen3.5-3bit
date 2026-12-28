# Three-bit weights for local Qwen3.5 inference at 4B

DedalusMoonlight · [qwen35-3bit](https://github.com/topics/qwen35-3bit) · [Code](https://github.com/DedalusMoonlight/qwen3.5-3bit) · [Model](https://huggingface.co/DedalusMoonlight/Qwen3.5-4B-3bit-Shift-Metal) · [Measurements](https://raw.githubusercontent.com/DedalusMoonlight/qwen3.5-3bit/main/studies/4B/results/metrics.json)

Can a seven-bit tag make three-bit weights more useful on a laptop? We tested a scale and shift rule selected on Qwen3.5-0.8B on a model with 4.21 billion text parameters. We reused the rule without retraining or tuning it on the larger checkpoint.

At exactly 1,814,851,072 bytes per model, the shared shift reduced perplexity from 12.533 to 12.448 against Q3_K with calibrated error feedback. The relative reduction was 0.68% (paired 95% interval 0.22% to 1.15%). It won 82 of 128 windows. The top-1 difference was +0.16 percentage points, with an interval spanning zero.

### Quality on the same text

| Text weights | GB | PPL 512 | Top-1 512 | PPL 128 |
|:---|---:|---:|---:|---:|
| Original weights | 8.412 | 11.808 | 49.60% | 19.577 |
| MLX 4-bit affine | 2.373 | 12.378 | 48.78% | 20.917 |
| Q4_K with feedback | 2.373 | 11.960 | 49.39% | 19.763 |
| Q3_K with feedback | 1.815 | 12.533 | 48.54% | 20.466 |
| Scale only | 1.815 | 12.506 | 48.52% | 20.511 |
| Constant shift | 1.815 | 12.448 | 48.70% | 20.269 |

Table 1. The primary sample has 65,536 WikiText-2 targets in windows of 512 predictions. A secondary sample has 16,384 targets in windows of 128. The samples use different source files. Compare perplexity (lower is better) and top-1 accuracy (higher is better) within columns. One GB is one billion bytes.

### Where the bytes went

Figure 1. Raw text weight payload. All 201 large matrices share one format per method, including the tied input and output matrix. The 225 smaller tensors retain 9,795,072 bytes of original storage. Counts exclude the tokenizer, manifest, vision tower, multi-token prediction module and runtime state.

The compressed model used 23.5% fewer weight bytes than MLX four-bit. Its primary perplexity was 0.56% higher, with an interval spanning zero. This does not establish equivalence. Q4_K with feedback scored 11.960 and retained higher quality at the larger budget.

## Does the shift improve predictions?

Our earlier 0.8B follow-up found 1.26% lower perplexity than a strengthened Q3_K comparator at matched size. We published the 4B comparison plan before scoring the larger checkpoint [1]. Both studies use the same calibration and evaluation windows. This tests transfer between models on familiar text. The data do not establish transfer across languages or domains.

### One tag for sixteen numbers

Each 256-weight block begins with 16 seven-bit tags, followed by 256 three-bit codes. The block costs 3.4375 bits per weight, or 3.4521 across the full text model. Each tag selects a signed scale s and an offset u from {0, +5/16, −5/16}. We reconstruct code q as s × (a[q] + u). The eight fixed levels a range from −4.125 to 3.125. A tag can shift the grid for all 16 positions without adding a field.

We captured uncentered input second moments at 129 locations using 4,096 calibration tokens. We added 2% of the mean diagonal to each diagonal entry, with a small floor. For each group, the encoder tested up to 15 nearby tags and uses a triangular factor to compensate for earlier rounding errors. It minimizes weighted squared residuals. The scale-only control sets u to zero and keeps the same search.

The ggml controls [2] use diagonal importance and an additional encoder that applies feedback between 256-weight blocks. As in the smaller study, their damped diagonals are multiplied by 1.15. The proposed encoder also compensates within groups. These comparisons evaluate complete encoders. MLX affine uses groups of 64, FP16 scales and biases [3].

### Paired changes in perplexity

| Comparator | 512 predictions per window | 128 predictions per window |
|:---|---:|---:|
| Q3_K with feedback | −0.682% [−1.147, −0.216] | −0.961% [−1.753, −0.198] |
| Scale only | −0.466% [−0.915, −0.004] | −1.180% [−1.953, −0.411] |
| MLX 4-bit affine | +0.560% [−0.005, +1.129] | −3.098% [−4.010, −2.200] |
| Q4_K with feedback | +4.079% [+3.612, +4.550] | +2.562% [+2.052, +3.078] |

Table 2. Percent change equals 100 × (constant-shift PPL / comparator PPL − 1). Negative values favor the shift. Brackets give pointwise 95% paired bootstrap intervals from 10,000 resamples of differences in mean negative log likelihood. We sampled 128 individual primary windows or 32 groups of four adjacent short windows. The intervals omit model selection, multiple comparisons and between-checkpoint variability.

Removing the shift while retaining the same tag search changed primary PPL from 12.448 to 12.506. The interval barely excludes zero. In a post hoc check, we dropped each of 33 nonempty regions in turn. The reduction against Q3_K stayed between 0.57% and 0.77%. Each region spans 16 adjacent positions in the source window index.

Data and scoring. We used the Qwen3.5-4B tokenizer [4] and PyTorch WikiText-2 files [5]. We kept literal unknown markers and added no special tokens. Main windows came from validation. The short and calibration windows were disjoint portions of the test file. State reset at each window. MLX-LM evaluated reconstructed FP32 weights. Perplexity is the exponential of pooled token mean negative log likelihood.

## Memory and speed on a laptop

We implemented a single-token Metal kernel on a 48 GB Apple M4 Pro running macOS 26.2. A group of 32 GPU threads computes one dot product. Each thread reads a tag and six bytes of codes at a time. Three 128 × 8 FP32 lookup tables cover the three scale centers. The kernel reads compressed weights directly, including the shared vocabulary projection.

| Decoder | Active GB | Peak GB | Steps/s | Trial range |
|:---|---:|---:|---:|---:|
| MLX 4-bit affine | 2.383 | 2.752 | 59.7 | 59.5–59.7 |
| Constant shift | 1.825 | 1.924 | 35.2 | 34.6–35.3 |

Table 3. Five trials per format with one stream, 16 warm-up steps and 64 synchronized cached steps using fixed input tokens. We report the median and range of steps per second through the logits. Timing excludes prompt preparation and sampling. Active memory is measured after loading. Peak is the highest timed MLX allocation across trials. These counters exclude cached free buffers and are distinct from process RSS.

### What a user can expect

After loading, the direct decoder used 1.825 GB of active MLX memory against 2.383 GB for MLX four-bit. It processed 35.2 cached steps per second against 59.7. The smaller allocation could help when weights consume most of a device’s memory budget. The prototype gives up throughput to obtain that saving.

An independent bit reader matched the C++ decoder for all 4,200,857,600 packed weights. Shifted tags occurred in 62.7% of the groups. In a separate comparison against the same weights reconstructed in FP32, the Metal decoder matched 32 of 32 top predictions. This check isolates numerical differences in decoding.

### Boundaries of the comparison

The measurements cover English next-token prediction and short cached decoding on one device. They do not measure chat preference, reasoning, visual input, long-context memory or prompt throughput. Different activation precision, mixed-precision GGUF policies and optimized kernels could change both rankings. Conversion used a dense model and large calibration buffers. Its memory requirements exceed those of the released decoder.

The method builds on second-order compensation in GPTQ [6] and related uses of scale bits in AAAC [7] and SHq [8]. We evaluate a specific scale and shift coupling. These experiments establish neither priority for the general idea nor a state-of-the-art ranking.

### Sources and reproduction

1. [4B comparison plan at commit ef7b27f.](https://github.com/DedalusMoonlight/qwen3.5-3bit/blob/ef7b27f/studies/4B/protocol.md)
2. [ggml quantizers at revision fd36a77c.](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-quants.c)
3. [MLX 0.33.0. Affine quantization.](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)
4. [Qwen team. Qwen3.5-4B, revision 851bf6e8.](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)
5. [PyTorch examples. WikiText-2.](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2)
6. [Frantar et al. GPTQ. arXiv 2210.17323.](https://arxiv.org/abs/2210.17323)
7. [IslamBouli and Jin. AAAC. arXiv 2605.08692.](https://arxiv.org/abs/2605.08692)
8. [Helcig et al. SHq. arXiv 2611.02966.](https://arxiv.org/abs/2611.02966)

Independent research note by DedalusMoonlight, prepared with assistance from OpenAI Codex. The linked implementation uses MLX-LM 0.32.2. The repository provides per-window measurements and scripts for recalculating the tables. The article has not undergone independent peer review.

[Reproduction instructions](https://github.com/DedalusMoonlight/qwen3.5-3bit/tree/main/studies/4B) · [Binary specification](https://github.com/DedalusMoonlight/qwen3.5-3bit/blob/main/studies/4B/FORMAT.md) · [Earlier 0.8B study](https://github.com/DedalusMoonlight/qwen3.5-3bit/blob/main/studies/0.8B/paper.md)
