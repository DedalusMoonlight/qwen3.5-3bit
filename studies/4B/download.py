"""Fetch the pinned Qwen3.5 text checkpoint (the upstream shards also contain vision tensors)."""

import hashlib, json, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def get(item):
    path = ROOT / item["rfilename"]
    tmp = path.with_suffix(path.suffix + ".part")
    if not path.exists():
        url = f"https://huggingface.co/Qwen/Qwen3.5-4B/resolve/{REV}/{path.name}"
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "4",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "30",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        if tmp.stat().st_size != item["size"]:
            raise ValueError(path.name)
    source = path if path.exists() else tmp
    if "lfs" in item:
        with source.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["sha256"]
    else:
        data = source.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            == item["blobId"]
        )
    if source == tmp:
        tmp.rename(path)
    print(path.name, "verified", flush=True)


if __name__ == "__main__":
    files = json.loads((ROOT / "upstream.json").read_text())
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(get, files))
