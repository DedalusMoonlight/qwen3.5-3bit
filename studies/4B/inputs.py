"""Use the very same calibration and evaluation windows as in the smaller model study."""

import hashlib
import json
from common import ROOT, OUT, TEMP, np
from tokenizers import Tokenizer
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/"
DIGESTS = {
    "test": "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
    "valid": "f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8",
}


def make_inputs():
    TEMP.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()

    def chunks(name, n):
        path = ROOT / f"wiki_{name}.txt"
        if not path.exists():
            with urlopen(BASE + name + ".txt", timeout=120) as src:
                data = src.read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
            raise ValueError(name)
        if not path.exists():
            path.write_bytes(data)
        ids = tok.encode(data.decode("utf-8"), add_special_tokens=False).ids
        return np.array(ids[: len(ids) // n * n], dtype="<i4").reshape(-1, n)

    test = chunks("test", 129)
    valid = chunks("valid", 513)
    groups = np.random.default_rng(20261228).permutation(len(test) // 4)
    indices = {
        k: (groups[a:b, None] * 4 + np.arange(4)).ravel()
        for k, a, b in [("cal", 0, 8), ("dev", 8, 12), ("short", 44, 76)]
    }
    x = {k: test[v] for k, v in indices.items()}
    picks = np.random.default_rng(20261230).permutation(len(valid))
    indices["main"] = picks[128:256]
    x["main"] = valid[indices["main"]]
    digests = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in x.items()}
    assert (
        digests["main"]
        == "1ad54b8174e20e9a7d49e335020a782b6e624bc9e61a0d833f9c94e5eab57eb4"
    )
    assert (
        len(set(np.concatenate([indices[k] for k in ["cal", "dev", "short"]]))) == 176
    )
    (OUT / "splits.json").write_text(
        json.dumps(
            dict(rows={k: v.tolist() for k, v in indices.items()}, digests=digests),
            indent=2,
        )
    )
    np.savez(TEMP / "tokens.npz", **x)
    print({k: v.shape for k, v in x.items()})


if __name__ == "__main__":
    make_inputs()
