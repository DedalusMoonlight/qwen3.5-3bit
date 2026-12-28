# Qwen3.5-4B on Apple silicon

**Tag** · `qwen35-3bit` · [Fixed comparison plan](protocol.md) · [Block layout](FORMAT.md)

The study tests a seven-bit shared tag for 16 three-bit weights. The primary method is `constant`. The primary comparator is `gg-q3_K-reg`. The text path includes the tied embedding and output matrix. It excludes the vision tower and multi-token prediction module. This code implements a custom binary format. It needs the included runtime for direct packed inference.

## Environment

The host for these experiments was a 48 GB Apple M4 Pro, macOS 26.2, Python 3.12.16 and Metal. The scripts use MLX 0.33.0, MLX-LM 0.32.2, NumPy 2.3.5 and Tokenizers 1.0.1. Start in this directory. The following commands assume [uv](https://docs.astral.sh/uv/) is installed.

```bash
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
bash install.sh
```

The installer puts the MLX model modules and Tokenizers in a local `vendor` directory. Keep that folder next to the scripts. Use a fresh environment to avoid unrelated modules shadowing the pinned model implementation.

## Generate text from the published weights

The [Hugging Face model](https://huggingface.co/DedalusMoonlight/Qwen3.5-4B-3bit-Shift-Metal) uses a project-specific data layout. The following commands download the four runtime files from the exact revision in [release.json](release.json), check SHA-256, and generate text. No original checkpoint or C++ compiler is needed for this path.

```bash
python3 fetch_packed.py weights
python3 generate.py --model weights "What is the capital of France? Give one word." --tokens 20
```

Pass `--raw` for plain next-token completion. The default prompt uses a minimal single-turn wrapper. The decoder only processes one token at a time, including prompt ingestion. It is not a vision model or an OpenAI-compatible server.

## Check the format without a checkpoint

For the C++ encoder and C decoder, install the Xcode Command Line Tools. The tests cover all tag values and the three input widths, including Metal multiplication and embedding access.

```bash
bash build.sh codec
python3 -m unittest -v test_format
```

## Reproduce the conversion and comparison

Work in a separate clone if you want to retain the original measurements. A full rerun writes fresh files under `results`. Allow about 40 GB of scratch space plus free memory for the dense reference. The full pipeline is substantially more expensive than running the packed model. Set aside time for both the CPU search and GPU scoring.

```bash
bash reproduce.sh
```

To build the proposed weights alone, run the following commands after setup.

```bash
python3 download.py
bash build.sh codec
python3 inputs.py
python3 common.py
python3 evaluate.py ref cal
python3 quant.py constant
python3 audit.py
python3 generate.py "What is the capital of France? Give one word." --tokens 20
```

- `download.py` verifies the original Hugging Face files against `upstream.json`. `inputs.py` verifies the two [WikiText-2 texts](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2). `splits.json` records the indices and token hashes used in the published comparison.
- `evaluate.py` uses the text module of MLX-LM, captures 129 uncentered input second moments and scores decoded FP32 weights. All methods use the same calibration sample where relevant. Tiny weights below an absolute value of 1e-30 are zeroed before quantization to avoid numerical underflow.
- `quant.py` calls the pinned [ggml quantizers](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-quants.c) for the controls. Our additional importance weighting, error feedback and regularization are explicit in this file. We do not apply mixed-precision GGUF policies. MLX affine uses FP16 source values and groups of 64.
- `offset.py` and `s7.cpp` implement the proposed search. `tables.py` holds the reconstruction rule. `audit.py` checks every quantized coefficient. `packed.py` uses native MLX affine operations or custom Metal kernels to process a single cached token at a time.
- `summarize.py` uses only NumPy and the saved measurements. It checks per-window counts and recomputes paired intervals. The denominator in each relative change is the comparator PPL. Lower values favor the constant shift.

Each timing process runs five trials with the same input IDs. It measures the model call through synchronized logits, excluding sampling and tokenization. A separate dense comparison uses 32 steps after timing. Allocation statistics are MLX counters, not whole-process memory. Binary hashes document a particular conversion. Other hardware and floating-point libraries may produce different rounding decisions.

## Sensitivity checks

After scoring the primary comparison, we also checked dependence on nearby windows. Run `python3 sensitivity.py` for the post hoc estimates in [sensitivity.json](results/sensitivity.json). The script groups selected windows by bins of 4, 8 and 16 consecutive source windows. Each bootstrap draw samples nonempty bins and retains the observed number of windows per bin. These are position-based clusters and can cross article boundaries.

The 16-window grouping produced 33 nonempty bins. Dropping each bin in turn gave a PPL reduction between 0.57% and 0.77% against the Q3_K feedback comparator. The paired 95% top-1 difference interval of −0.06 to +0.37 percentage points includes zero. These checks complement the primary window bootstrap. They are exploratory and concern only the same validation text.
