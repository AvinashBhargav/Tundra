# SPDX-License-Identifier: MIT
"""CPU-only activation checks. No checkpoint, CUDA or Transformers required."""
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch as t
except ModuleNotFoundError:
    t = None
else:
    from tools import tundra_frost_calibrate as cal


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


@unittest.skipUnless(t is not None, "PyTorch is required by the calibrator")
class Calibration(unittest.TestCase):
    def test_cuda_down_blocks(self):
        # Unequal half-block peaks, ties of both signs, zeros, and a non-half scale.
        x = t.tensor([[0.5, 1.5, -2.5, -3.5] + [0.0] * 59 + [-127.0],
                      [0.0] * 64, [0.0231 * i for i in range(-32, 32)],
                      [1.2345] * 32 + [-0.000015] * 32])
        d, codes = cal.down_q8(x.reshape(2, 128))
        self.assertEqual((d.dtype, codes.dtype), (t.float32, t.int8))
        for i, row in enumerate(x.tolist()):
            scale = f32(max(map(abs, row)) / 127.0)
            inv = f32(1 / scale) if scale else 0.0
            expected = [max(-127, min(127, round(f32(v * inv)))) for v in row]
            self.assertEqual(d[i].item(), scale)
            self.assertEqual(codes[i].tolist(), expected)
        actual = cal.down_a8(x)
        self.assertEqual(actual.dtype, t.float32)
        self.assertTrue(t.equal(actual, codes * d))
        self.assertFalse(t.equal(actual, cal.a8(x)))
        self.assertEqual(cal.down_a8(x[:0]).shape, (0, 64))
        with self.assertRaises(ValueError):
            cal.down_q8(x[:, :32])

    def test_recorded_gu_routes_and_reference_error(self):
        ids = t.tensor([[2, 0], [1, 2]])
        order = ids.T.contiguous().flatten().argsort(stable=True)
        gu = t.ones(2, 2, 1024)
        gu[:, :, 512:] *= t.tensor([[4, 1], [2, 5]])[..., None]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gu0-0.pt"
            t.save({"ids": ids, "gu": gu}, path)
            actual = cal.recorded_down(path, ids, order)
            with self.assertRaises(ValueError):
                cal.recorded_down(path, ids.flip(1), order)
        t.testing.assert_close(actual[:, 0], t.tensor([1., 2., 4., 5.]) * t.sigmoid(t.tensor(1.)))
        ref = t.zeros_like(actual)
        scale = t.full((3, 512), 2.0)
        H, C = cal.gram(ref, t.ones(4, 1), scale, [1, 1, 2], cal.down_a8, actual)
        q = cal.down_a8(actual / 2)
        self.assertEqual(H[0, 0, 0, 0], q[0, 0].square())
        self.assertTrue(t.equal(C, -H))

    def test_projected_activations_leave_forward_and_legacy_unchanged(self):
        rng = t.Generator().manual_seed(42)
        x, gu, down = [t.randn(*shape, generator=rng).bfloat16()
                       for shape in [(3, 64), (1, 128, 64), (1, 64, 64)]]
        e = SimpleNamespace(gate_up_proj=gu, down_proj=down, gu_path=None)
        ids, prob = t.zeros(3, 1, dtype=t.long), t.ones(3, 1, dtype=x.dtype)
        e.buf = None
        ref = cal.routed(e, x, ids, prob)
        for mode in (False, True):
            e.buf, e.cuda_down = [], mode
            self.assertTrue(t.equal(cal.routed(e, x, ids, prob), ref))
            projected = e.buf[0][5]
            if mode:
                expected = cal.swiglu(cal.decode_gu_input(x) @ gu[0].float().T)
                self.assertTrue(t.equal(projected, expected))
                self.assertFalse(t.equal(projected, e.buf[0][1].float()))
            else:
                self.assertIsNone(projected)
        # The legacy path preserves both FP16 scales and BF16 reconstruction.
        v = x.float().reshape(-1, 32)
        d = v.abs().amax(1, True) / 127
        legacy = ((v / d).round().clamp(-127, 127) * d.half().float()).view_as(x).bfloat16()
        self.assertTrue(t.equal(cal.a8(x), legacy))

    def test_down_mode_only_changes_the_down_gram(self):
        x = t.linspace(-1, 2, 128).reshape(2, 64).bfloat16()
        ids = t.tensor([0, 1])
        args = (x, ids, t.ones(2, 1), [1, 1] + [0] * 254)
        with patch.object(cal, "gram", wraps=cal.gram) as gram:
            for down, mode, want in [(True, {}, cal.down_a8),
                                     (True, {"down_act_mode": "legacy_k32"}, cal.a8),
                                     (False, {}, cal.a8)]:
                result = cal.summarize(*args, down, False, **mode)
                self.assertIs(gram.call_args.args[4], want)
                self.assertTrue(t.isfinite(result["H"]).all())

    def test_margin_bypasses_gram_and_preserves_moments(self):
        x = t.ones(2, 64, dtype=t.bfloat16)
        ids = t.tensor([0, 1])
        with patch.object(cal, "gram", side_effect=AssertionError("unexpected GPTAQ")):
            for down in (True, False):
                result = cal.summarize(x, ids, t.ones(2, 1), [1, 1] + [0] * 254, down, True)
                self.assertEqual(set(result), {"weighted", "eff", "scale"})
                self.assertTrue(t.equal(result["weighted"], t.ones(3, 256, 64)))
                self.assertTrue(t.equal(result["scale"], t.ones(256, 64)))
                self.assertEqual(result["eff"].flatten().tolist(), [1., 1.] + [0.] * 254)


if __name__ == "__main__":
    unittest.main()
