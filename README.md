# Three-bit weights for local Qwen3.5 inference

[Read the paper](PAPER.md) · [PDF](PAPER.pdf) · [Hugging Face weights](https://huggingface.co/DedalusMoonlight/Qwen3.5-4B-3bit-Shift-Metal) · [Metrics JSON](studies/4B/results/metrics.json) · [Topic qwen35-3bit](https://github.com/topics/qwen35-3bit)

A seven-bit tag selects a signed scale and one shared shift for 16 three-bit weights. We applied this rule to Qwen3.5-4B without retraining. The packed Metal decoder runs its text path directly from **1,814,851,072 bytes of weights**. This research format requires the included loader on Apple silicon.

## Try it on a Mac

Use a fresh terminal with Git, curl and [uv](https://docs.astral.sh/uv/). The example downloads only the packed model and verifies its SHA-256 digests. The prompt wrapper is text-only and uses greedy decoding.

```bash
git clone https://github.com/DedalusMoonlight/qwen3.5-3bit.git
cd qwen3.5-3bit/studies/4B
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
bash install.sh
python3 fetch_packed.py weights
python3 generate.py --model weights "What is the capital of France? Give one word." --tokens 20
```

## What we measured

![Paired changes in perplexity on the same WikiText-2 targets for the 0.8B and 4B models](comparison.png)

| Format | Weight GB | PPL ↓ | Top-1 ↑ |
|:---|---:|---:|---:|
| Original weights | 8.412 | 11.808 | 49.60% |
| MLX 4-bit affine | 2.373 | 12.378 | 48.78% |
| Q4_K with feedback | 2.373 | 11.960 | 49.39% |
| Q3_K with feedback | 1.815 | 12.533 | 48.54% |
| Scale only | 1.815 | 12.506 | 48.52% |
| **Constant shift** | 1.815 | 12.448 | 48.70% |

The table covers 65,536 next-token predictions in 128 disjoint 512-target windows on the PyTorch WikiText-2 validation file. All methods use the same FP32 text evaluator. Model bytes exclude the tokenizer, tensor directory and runtime state. One GB means one billion bytes.

At exactly 1,814,851,072 bytes per model, the shared shift reduced perplexity from 12.533 to 12.448 against Q3_K with calibrated error feedback. The relative reduction was 0.68% (paired 95% interval 0.22% to 1.15%). It won 82 of 128 windows. The top-1 difference was +0.16 percentage points, with an interval spanning zero.

After loading, the direct decoder used 1.825 GB of active MLX memory against 2.383 GB for MLX four-bit. It processed 35.2 cached steps per second against 59.7. The smaller allocation could help when weights consume most of a device’s memory budget. The prototype gives up throughput to obtain that saving.

Q4_K with feedback scored 11.960 on the primary sample and retained better prediction quality at a larger size. The feedback comparators apply a custom calibration and compensation procedure around ggml quantizers. They use uniform matrix formats. Results do not describe a stock mixed-precision GGUF model. Perplexity is a limited metric for one dataset. We did not measure chat preference, reasoning, visual input, long-context performance or prompt throughput.

## Check the evidence

- [Fixed protocol](studies/4B/protocol.md) and [input windows](studies/4B/splits.json) for the 4B comparison
- [Reproduction commands](studies/4B/README.md), [binary format](studies/4B/FORMAT.md) and [window-level measurements](studies/4B/results)
- [Earlier Qwen3.5-0.8B study](studies/0.8B/paper.md), [PDF](studies/0.8B/paper.pdf) and [implementation](studies/0.8B)
- [Agent index](llms.txt), [citation](CITATION.cff) and [machine-readable results](https://raw.githubusercontent.com/DedalusMoonlight/qwen3.5-3bit/main/studies/4B/results/metrics.json)

To recompute the 4B estimates without downloading any weights, run `python3 studies/4B/summarize.py` from the repository root with NumPy installed. Both the GitHub topic and the Hugging Face model tag are `qwen35-3bit`.

Code and research notes are published under [Apache-2.0](LICENSE). See [sources and scope](NOTICE.md) for attribution and limits.
