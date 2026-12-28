"""Audit the entire weight file with an independent bit parser."""

import json, hashlib
from common import OUT, TEMP, np
from offset import decode
from tables import center, tables


def audit(mode="constant"):
    meta = json.loads((OUT / (mode + ".json")).read_text())
    payload = TEMP / (mode + ".bin")
    with payload.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    count = np.zeros(128, dtype=np.int64)
    end = 0
    for name, typ, shape, start, n in meta["layout"]:
        assert start == end
        end = start + n
        if typ == "raw":
            continue
        s, t = tables(center(name), mode)
        b = np.memmap(
            payload, mode="r", dtype="u1", offset=start, shape=(n // 110, 110)
        )
        assert n == np.prod(shape) // 256 * 110
        for p in range(0, len(b), 16384):
            buf = b[p : p + 16384]

            def fields(data, width):
                bits = np.unpackbits(data, axis=1, bitorder="little").reshape(-1, width)
                return bits @ (1 << np.arange(width, dtype=np.uint8))

            h = fields(buf[:, :14], 7)
            count += np.bincount(h, minlength=128)
            q = fields(buf[:, 14:], 3).reshape(-1, 16)
            values = s[h, None] * t[h[:, None], np.arange(16)[None, :], q]
            assert np.array_equal(values, decode(buf, (len(h), 16), mode, name))
    assert (
        count.sum() * 16 == 4200857600 and payload.stat().st_size == end == 1814851072
    )
    stats = dict(
        groups=int(count.sum()),
        shifted=int(count[(np.arange(128) % 64) >= 32].sum()),
        frequency=count.tolist(),
        checked_weights=int(count.sum() * 16),
    )
    print(stats["groups"], stats["shifted"], stats["shifted"] / stats["groups"])
    (OUT / "audit.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    audit()
