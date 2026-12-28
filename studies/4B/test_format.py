"""Exercise tag boundaries, all eight codes, and cached Metal operations without the checkpoint."""

import unittest
from common import np
from offset import compact, decode, tables, center

NAME = "layers.0.mlp.down_proj.weight"


def sample(rows=128, cols=2560):
    # Independent reference, including tag zero, sign zero and the last packed bit.
    n = rows * cols // 16
    k = np.arange(n, dtype="i4")
    h = ((k // 16 + (k % 16) * 7) % 128).astype("u1")
    q = ((k[:, None] // 128 + np.arange(16)[None, :]) % 8).astype("u1")
    bits = ((q[:, :, None] >> np.arange(3)) & 1).astype("u1")
    data = np.packbits(bits.reshape(n, 48), axis=1, bitorder="little")
    blocks = np.concatenate([h[:, None], data], axis=1).reshape(rows, -1, 7)
    packed = compact(blocks)
    s, t = tables(center(NAME), "constant")
    expected = (s[h, None] * t[h[:, None], np.arange(16), q]).reshape(rows, cols)
    return packed, expected


class TestCode(unittest.TestCase):
    def test_exact(self):
        for d in (2560, 4096, 9216):
            b, w = sample(cols=d)
            self.assertEqual(b.nbytes, w.size * 110 // 256)
            np.testing.assert_array_equal(w, decode(b, w.shape, "constant", NAME))

    def test_only_offset_changes(self):
        for c in (39, 45, 50):
            s, t = tables(c, "constant")
            s0, t0 = tables(c, "scale")
            np.testing.assert_array_equal(s, s0)
            for tag in range(128):
                m = tag % 64
                shift = 0.0 if m < 32 else (0.3125 if m < 48 else -0.3125)
                np.testing.assert_array_equal(t[tag] - t0[tag], np.full((16, 8), shift))

    def test_metal(self):
        from packed import Packed, mx

        for d in (2560, 4096, 9216):
            b, w = sample(cols=d)
            layer = Packed(NAME, "constant", w.shape, b.ravel())
            x = np.random.default_rng(42).normal(size=(1, 1, d)).astype("f4")
            actual = np.asarray(layer(mx.array(x)))
            np.testing.assert_allclose(actual, x @ w.T, atol=2e-5, rtol=1.0e-4)
            layer.embedding = True
            for i in [0, 127]:
                np.testing.assert_array_equal(
                    np.asarray(layer(mx.array([[i]])))[0, 0], w[i]
                )


if __name__ == "__main__":
    unittest.main()
