"""Download verified model data only. The decoder comes from this repository."""

import hashlib
import json
from pathlib import Path
import subprocess
import argparse


def verify(path, expected):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("weights"))
    folder = parser.parse_args().folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    spec = json.loads(Path(__file__).with_name("release.json").read_text())
    for name in ["qwen-config.json", "tokenizer.json", "constant.json", "constant.bin"]:
        digest = spec["sha256"][name]
        dest = folder / name
        if dest.exists():
            if not verify(dest, digest):
                raise ValueError(f"Unexpected file at {dest}. Select another folder.")
        else:
            tmp = folder / (name + ".part")
            url = f"https://huggingface.co/DedalusMoonlight/Qwen3.5-4B-3bit-Shift-Metal/resolve/{spec['revision']}/{name}"
            subprocess.run(
                [
                    "curl",
                    "-fL",
                    "--retry",
                    "4",
                    "--retry-delay",
                    "2",
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=True,
            )
            if not verify(tmp, digest):
                raise ValueError(f"Hash mismatch for {tmp}")
            tmp.rename(dest)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
