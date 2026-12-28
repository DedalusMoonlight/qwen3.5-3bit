# Three-bit weights for local Qwen3.5 inference

This archive contains the study code, tensor manifests, window-level losses and hit counts, exact sample indices, timing observations, logit checks and paired estimates. It contains no model, datasets, compiled libraries or third-party source. The target is the **text** path of Qwen/Qwen3.5-0.8B. All commands below run from the extracted directory.

## Check the numbers without a GPU

Python 3.12 and NumPy 2.3.5 suffice. Run `python3 summarize.py` to regenerate `results/aggregate.csv` and `results/paired.csv` from the saved measurements. The paired change is 100 times (PPL of the candidate divided by PPL of comparison minus one). A negative value favors the candidate. It is ridge throughout except in the follow-up, which tests constant. The interval is a percentile interval from 10,000 paired resamples of differences in mean negative log likelihood, transformed back to a relative PPL change. `CD` pools two sets of 64 windows with 128 targets each. `valid512` has 128 separate 512-target windows on the validation file. The two sets have different context lengths and should be compared **within** columns. `results/plan.txt` is a local selection note. The longer check was added after the C/D comparison. A final `followup` comparison of the constant shift was specified after seeing results on that longer sample. Its 128 windows were disjoint from that sample. See `results/followup-plan.txt`.

## Reproduce the full run

Use a fresh extraction. Re-running overwrites the included measurement files. The tested host was an Apple M4 Pro with macOS 26.2, Xcode Command Line Tools, Python 3.12.16 and Metal enabled. Allow approximately 11 GB of temporary space for the full sweep. A complete run takes several minutes. Use a virtual environment or another isolated Python installation. The local `vendor` path is intentional. The model modules are loaded directly to avoid requiring the full CLI stack.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.3.5
python3 -m pip install --only-binary=:all: --no-deps --target vendor mlx==0.33.0 mlx-metal==0.33.0 mlx-lm==0.32.2 tokenizers==1.0.1
bash reproduce.sh
```

`fetch.py` verifies SHA-256 digests of the source checkpoint, tokenizer, config and texts. `build.sh` fetches the pinned llama.cpp revision and links its ggml quantization functions with a small local host. The scripts use public Hugging Face and GitHub endpoints. Use is subject to the upstream terms. Run from a normal terminal with GPU access. Backend changes can alter floating-point rounding, discrete choices and timings. Binary hashes document the reference run. They are not portability guarantees.

## Build just the proposed format and run a prompt

After the same Python environment setup, a shorter path omits the ggml dependency and control sweep.

```bash
python3 fetch.py
bash build.sh codec
python3 common.py
python3 evaluate.py ref cal
python3 quant.py ridge constant
python3 check_codec.py
python3 generate.py "What is the capital of France? Answer in one word." --tokens 20
```

`generate.py` uses a minimal single-turn wrapper and greedy decoding. Use `--mode constant` for the simpler variant. Pass `--raw` for a plain text prefix. Prompt tokens are processed one at a time. `temp/ridge.bin` and `results/ridge.json` must stay together. Generation also needs `config.json`, `tokenizer.json`, the Python sources and dependencies. It does not open the original checkpoint, read calibration matrices or require the encoder library. `python3 packed.py ridge` additionally needs the checkpoint and token windows for its post-timing dense validation. The payload is a research format, incompatible with standard GGUF loaders.

## File guide and method names

- `common.py` reads the pinned safetensors layout and creates deterministic sample windows. Raw identifiers in `results/splits.json` refer to non-overlapping 129-token windows. TinyStories indices follow the delimiter split in the code.
- `evaluate.py` collects 97 input second-moment matrices and scores reconstructed FP32 weights. `crosscheck.py` and `crosslong.py` compare against MLX-LM. Both paths use the MLX-LM gated delta operation.
- `quant.py` packs controls and reconstructs all formats. `offset.py` and `s7.cpp` implement the proposed tag, candidate search and feedback. `check_codec.py` independently unpacks the bit fields with NumPy and compares every reconstructed coefficient to the C++ decoder.
- `ridge` uses Walsh offsets and extra diagonal damping. `ridge0` removes offsets alone. `walsh` and `scale` omit extra damping, respectively with and without offsets. `constant` and `stripe` use constant or alternating offset patterns without extra damping. Every variant has the same payload.
- `gg-*-im` uses diagonal input importance. `-fb` adds feedback across 256-weight blocks. `-reg` also applies the same extra damping as ridge. The unsuffixed Q3_K has neither importance nor feedback. `mlx-3-64` and `mlx-4-64` use the native affine quantizer with FP16 inputs and 64 weights per group. No mixed precision file policies were used.
- `long.py` runs the separate 512-target check. `followup.py` then evaluates the next 128 windows from the same random permutation. `packed.py` uses one process per format. Timings include synchronized logits, exclude tokenization and sampling, and use the same fixed input stream. Active and peak figures come from the MLX allocator. The reference and packed forward paths use FP32 activations.
- `results/<mode>.json` describes contiguous tensor bytes and the payload digest. `results/<mode>-<split>.json` contains loss sums and hit counts for each window. `results/runtime-*.json` holds all five trials. `results/audit.json` gives the tag histogram.

The paper reports a narrow comparison. PPL on short samples does not establish reasoning, chat quality, long-context performance or global leadership.

