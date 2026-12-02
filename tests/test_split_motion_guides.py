import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from src.frame_interpolation.guides import DLSSGGuideGenerator


class Timings:
    def __init__(self):
        self.names = []

    @contextmanager
    def measure(self, name):
        self.names.append(name)
        yield


class SplitMotionGuidesTests(unittest.TestCase):
    @staticmethod
    def frame(value):
        return np.full((64, 64, 4), value, dtype=np.uint8)

    def test_pairs_are_owned_and_ordered_even_when_finish_is_delayed(self):
        generator = DLSSGGuideGenerator(64, 64)
        frame = self.frame(10)
        first = generator.prepare(frame)
        second = generator.prepare(self.frame(11))
        third = generator.prepare(self.frame(11))
        frame[:] = 100
        self.assertEqual(int(first.current[0, 0]), 10)
        self.assertIs(second.previous, first.current)
        self.assertIs(third.previous, second.current)
        self.assertFalse(first.current.flags.writeable)
        self.assertFalse(second.current.flags.writeable)
        self.assertTrue(generator.finish(generator.estimate(first)).reset)
        self.assertTrue(generator.finish(generator.estimate(third)).duplicate)

    def test_force_reset_cut_duplicate_and_owned_zero_outputs(self):
        generator = DLSSGGuideGenerator(64, 64)
        first = generator.process(self.frame(0))
        duplicate = generator.process(self.frame(0), force_reset=True)
        cut = generator.process(self.frame(255))
        self.assertEqual((first.reset, first.scene_score, first.duplicate, first.confidence),
                         (True, 1.0, False, 0.0))
        self.assertEqual((duplicate.reset, duplicate.duplicate, duplicate.confidence), (True, True, 1.0))
        self.assertEqual((cut.reset, cut.duplicate, cut.confidence), (True, False, 0.0))
        first.motion[:] = 4
        self.assertTrue(np.all(duplicate.motion == 0))
        self.assertTrue(np.all(cut.motion == 0))

    def test_flow_scaling_finite_repair_confidence_and_reset(self):
        generator = DLSSGGuideGenerator(128, 64, flow_width=64)
        generator.prepare(np.zeros((64, 128, 4), dtype=np.uint8))
        pair = generator.prepare(np.full((64, 128, 4), 1, dtype=np.uint8))
        flow = np.ones((64, 128, 2), dtype=np.float32)
        flow[0, 0, 0] = np.nan
        with patch.object(generator, '_calculate', return_value=flow):
            estimated = generator.estimate(pair)
        flow[:] = 9
        result = generator.finish(estimated)
        self.assertFalse(result.reset)
        self.assertAlmostEqual(result.confidence, 1 - 1 / (64 * 128))
        np.testing.assert_array_equal(result.motion[0, 0], [0, 0])
        np.testing.assert_array_equal(result.motion[1, 1], [2, 1])
        self.assertTrue(np.isnan(estimated.flow[0, 0, 0]))
        invalid = np.full((64, 128, 2), np.nan, dtype=np.float32)
        with patch.object(generator, '_calculate', return_value=invalid):
            result = generator.finish(generator.estimate(pair))
        self.assertTrue(result.reset)
        self.assertEqual(result.confidence, 0.0)
        self.assertTrue(np.all(result.motion == 0))

    def test_wrapper_matches_staged_calls_and_reports_stage_timings(self):
        sync = DLSSGGuideGenerator(64, 64)
        split = DLSSGGuideGenerator(64, 64)
        split.timings = Timings()
        fake_flow = np.full((64, 64, 2), 0.25, dtype=np.float32)
        class Flow:
            def calc(self, current, previous, output):
                return fake_flow.copy()
        sync.flow = split.flow = Flow()
        for value, force in [(0, False), (1, False), (1, False), (200, False), (201, True)]:
            rgba = self.frame(value)
            a = sync.process(rgba, force_reset=force)
            b = split.finish(split.estimate(split.prepare(rgba, force_reset=force)))
            self.assertEqual((a.reset, a.scene_score, a.duplicate, a.confidence),
                             (b.reset, b.scene_score, b.duplicate, b.confidence))
            np.testing.assert_array_equal(a.motion, b.motion)
        self.assertTrue({'interpolation_motion_grayscale', 'interpolation_motion_scene_check',
                         'interpolation_motion_estimate', 'interpolation_motion_resize',
                         'interpolation_motion_finish'}.issubset(split.timings.names))


if __name__ == '__main__':
    unittest.main()
