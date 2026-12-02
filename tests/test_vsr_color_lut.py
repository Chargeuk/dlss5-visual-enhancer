import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.upscale.image import processor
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
    def test_owned_lut_all_values_and_resized_alpha(self):
        if not processor._IN_PLACE_LUT_AVAILABLE:
            self.skipTest('OpenCV in-place LUT unavailable')
        values = np.arange(256, dtype=np.uint8)
        frame = np.stack((values, values[::-1], values, values), axis=1).reshape(1, 256, 4)
        alpha = np.arange(15, dtype=np.uint8).reshape(3, 5) * 17
        for mask in (None, alpha):
            with self.subTest(alpha=mask is not None):
                owned = bytearray(frame.tobytes())
                expected = legacy_to_srgb(owned, 256, 1, mask)
                # The fast path must not invoke NumPy's full-frame RGB table indexing.
                with patch.object(processor, '_WORKER_TO_SRGB', object()):
                    actual = worker_to_srgb(owned, 256, 1, mask, in_place=True)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(np.shares_memory(actual, np.frombuffer(owned, dtype=np.uint8)))

    def test_numpy_fallback_and_timing_report_effective_path(self):
        class Timings:
            def __init__(self):
                self.names = []

            @contextmanager
            def measure(self, name):
                self.names.append(name)
                yield

        original = bytes(range(60))
        timing = Timings()
        with patch.object(processor, '_IN_PLACE_LUT_AVAILABLE', False):
            owned = bytearray(original)
            actual = worker_to_srgb(owned, 5, 3, None, in_place=True, timings=timing)
        np.testing.assert_array_equal(actual, legacy_to_srgb(original, 5, 3, None))
        self.assertEqual(timing.names, ['vsr_output_numpy'])
        self.assertTrue(np.shares_memory(actual, np.frombuffer(owned, dtype=np.uint8)))
        if processor._IN_PLACE_LUT_AVAILABLE:
            timing = Timings()
            worker_to_srgb(bytearray(original), 5, 3, None, in_place=True, timings=timing)
            self.assertEqual(timing.names, ['vsr_output_lut'])

    def test_in_place_failure_does_not_retry_partially_modified_pixels(self):
        if processor.cv2 is None:
            self.skipTest('OpenCV unavailable')
        owned = bytearray(range(24))
        def partial_failure(src, table, *, dst):
            dst.flat[0] = 99
            raise RuntimeError('partial conversion')
        with patch.object(processor, '_IN_PLACE_LUT_AVAILABLE', True), \
             patch.object(processor.cv2, 'LUT', side_effect=partial_failure):
            with self.assertRaisesRegex(RuntimeError, 'partial conversion'):
                worker_to_srgb(owned, 3, 2, None, in_place=True)
        self.assertEqual(owned[0], 99)
        self.assertEqual(owned[1:], bytearray(range(1, 24)))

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
