"""Single-turn, greedy, text-only example using just the packed payload and its manifest."""

from packed import load_packed, ROOT, mx
from pathlib import Path
from tokenizers import Tokenizer
import argparse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text")
    p.add_argument(
        "--mode",
        default="constant",
        choices=("constant", "scale", "mlx-4-64", "mlx-3-64"),
    )
    p.add_argument(
        "--model", type=Path, help="Directory containing the published model files"
    )
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument(
        "--raw", action="store_true", help="Use a plain prefix without a chat wrapper"
    )
    a = p.parse_args()
    tok = Tokenizer.from_file(str((a.model or ROOT) / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    prefix = (
        a.text
        if a.raw
        else "<|im_start|>user\n"
        + a.text
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    ids = tok.encode(prefix, add_special_tokens=False).ids
    if not ids:
        raise ValueError("Provide a nonempty prompt")
    model = load_packed(a.mode, a.model)
    if max(ids) >= 248320:
        raise ValueError("Prompt ID outside the vocabulary")
    cache = model.make_cache()

    def step(v):
        y = model(mx.array([[v]]), cache=cache)
        mx.eval(y)
        return y

    for v in ids:
        y = step(v)
    out = []
    for _ in range(a.tokens):
        v = int(mx.argmax(y[0, -1]))
        if v in (248044, 248046):
            break
        out.append(v)
        y = step(v)
    print(tok.decode(out))


if __name__ == "__main__":
    main()
