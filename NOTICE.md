# Sources and scope

The original code and research notes in this repository are released under Apache-2.0. The independent study uses the public handle DedalusMoonlight. The experiments and software were developed with assistance from OpenAI Codex. The results are local measurements on one machine and have not undergone independent peer review.

The [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) checkpoints and tokenizers come from the Qwen team. The upstream 4B license includes Copyright 2026 Alibaba Cloud. Our weight conversion extracts the text path and changes its representation. This is an independent project with no endorsement from Qwen, Apple or ggml.

We use [MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm) and the [ggml quantization code](https://github.com/ggml-org/llama.cpp). Build and installation scripts retrieve these dependencies separately. The repository includes no upstream model weights or dataset texts. Dataset sources include [WikiText-2](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2) and, for the smaller study, [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Follow the upstream terms when obtaining and using those resources.
