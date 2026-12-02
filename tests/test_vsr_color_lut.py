import unittest

import numpy as np
from PIL import Image

from src.upscale.image.processor import srgb_to_worker, worker_to_srgb


def legacy_to_worker(rgba):
    rgb = rgba[..., :3].astype(np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    packed = np.empty_like(rgba)
    packed[..., :3] = np.rint(np.clip(linear, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    packed[..., 3] = 255
    return np.ascontiguousarray(packed)


def legacy_to_srgb(data, width, height, alpha):
    rgba = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4).copy()
    linear = (rgba[..., :3].astype(np.float32) / 255) ** 2.2
    rgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    rgba[..., :3] = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    if alpha is None:
        rgba[..., 3] = 255
    else:
        with Image.fromarray(alpha) as mask, mask.resize((width, height), Image.Resampling.LANCZOS) as scaled:
            rgba[..., 3] = np.asarray(scaled)
    return rgba


class VSRColorLookupTests(unittest.TestCase):
    def test_all_byte_values_match_original_formulas_both_directions(self):
        values = np.arange(256, dtype=np.uint8)
        rgba = np.empty((1, 256, 4), dtype=np.uint8)
        rgba[0, :, 0], rgba[0, :, 1], rgba[0, :, 2], rgba[0, :, 3] = values, values[::-1], values, values
        original = rgba.copy()
        packed = srgb_to_worker(rgba)
        np.testing.assert_array_equal(packed, legacy_to_worker(rgba))
        np.testing.assert_array_equal(rgba, original)
        self.assertTrue(packed.flags.c_contiguous)
        self.assertTrue(np.all(packed[..., 3] == 255))
        payload = rgba.tobytes()
        for alpha in (None, values.reshape(1, 256)):
            np.testing.assert_array_equal(worker_to_srgb(payload, 256, 1, alpha),
                                          legacy_to_srgb(payload, 256, 1, alpha))
        self.assertEqual(payload, original.tobytes())

    def test_strided_frames_and_resized_alpha_match_original(self):
        source = np.random.default_rng(17).integers(0, 256, (16, 30, 4), dtype=np.uint8)
        view = source[::2, ::-2]
        original = source.copy()
        self.assertFalse(view.flags.c_contiguous)
        actual = srgb_to_worker(view)
        np.testing.assert_array_equal(actual, legacy_to_worker(view))
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_array_equal(source, original)
        alpha = view[..., 3].copy()
        payload = np.random.default_rng(18).integers(0, 256, (12, 20, 4), dtype=np.uint8).tobytes()
        np.testing.assert_array_equal(worker_to_srgb(memoryview(payload), 20, 12, alpha),
                                      legacy_to_srgb(payload, 20, 12, alpha))

    def test_non_byte_input_retains_previous_behavior(self):
        source = np.arange(64, dtype=np.float32).reshape(4, 4, 4) * 3.1
        original = source.copy()
        np.testing.assert_array_equal(srgb_to_worker(source), legacy_to_worker(source))
        np.testing.assert_array_equal(source, original)


if __name__ == '__main__':
    unittest.main()
