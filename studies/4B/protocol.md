# Transfer to Qwen3.5-4B

This plan fixes the 4B comparison before evaluating this checkpoint on the target texts. The short and main texts have already been examined on 0.8B. This is a model transfer experiment. No external preregistration is implied.

## Question

Does the group-constant shift selected on Qwen3.5-0.8B reduce perplexity against Q3_K with calibrated error feedback on [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) at equal weight payload?

- Keep the 0.8B scalar grid, log-scale centers, ±5/16 shift, seven-bit tag search and 2% mean-diagonal damping unchanged. Use no additional diagonal multiplier for this encoder.
- Pack the same 201 large text matrices for each method, including the tied input/output matrix. Each 256 weights use 110 bytes in the proposed and Q3_K encodings. Leave smaller tensors at source precision. Exclude image processing, the vision tower and multi-token prediction.
- The main comparator uses ggml Q3_K with diagonal input importance, cross-block feedback and a 1.15 multiplier on the damped diagonal. This is the strengthened comparator used in the 0.8B follow-up. It is a custom encoder around ggml, distinct from a stock GGUF file policy.
- Additional controls include the original weights, the same tag search with zero shift, native MLX affine four-bit quantization with groups of 64, and Q4_K with the same feedback as Q3_K. All quality scores use the same MLX-LM FP32 text forward after decoding.

## Samples and estimates

Use [PyTorch WikiText-2](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2). Preserve literal unknown markers. Tokenize the complete file with the base tokenizer and no added special tokens, then partition it into non-overlapping windows. Reset recurrent state and attention at each window.

- Calibrate on 32 test-file windows of 128 inputs each, separated from evaluation. Use no gradients. A first-layer timing check on partial weights is excluded from all scores and calibration.
- The primary sample has 128 validation-file windows of 513 tokens. Use positions 128 through 255 of the permutation with NumPy seed 20261230. This exactly reuses the 65,536-target 0.8B follow-up.
- The secondary sample pools the prior C and D groups, with 16,384 targets on 128 test-file windows. [Window indices and token hashes](splits.json) identify the samples.
- Compute PPL as the exponential of pooled token NLL. Report 100 × (candidate PPL / comparator PPL − 1), top-1 accuracy, and percentile intervals with 10,000 paired resamples of differences in window mean NLL. Use seed 20270101 for the main windows and 20261229 for the 32 groups of four adjacent short windows. A negative change favors the proposed encoder. Intervals are pointwise.
- Measure the two directly executable compressed formats on one Apple M4 Pro with five trials, each using 16 warm-up steps and 64 synchronized single-token steps. Check 32 cached predictions against the dense reconstruction. Report model bytes and MLX allocations separately.

The comparison addresses weight storage, next-token likelihood and short single-stream inference. It cannot establish chat capability, general superiority, or peak memory on long prompts.

