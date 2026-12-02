from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

from src.frame_interpolation.guides import Guide
from src.frame_interpolation.processor import DLSSGStage
from src.frame_interpolation.stream import InterpolationStream


class FakeGuide:
    def __init__(self, width, height):
        self.zero = np.zeros((height, width, 2), dtype=np.float16)
        self.previous = None
        self.timings = None

    def prepare(self, rgba, *, force_reset=False):
        value = int(rgba[0, 0, 0])
        previous, self.previous = self.previous, value
        return previous, value, force_reset

    def estimate(self, value):
        return value

    def finish(self, value):
        previous, current, forced = value
        # A reset discovered only after estimation models invalid flow confidence.
        reset = previous is None or forced or current == 200
        return Guide(self.zero, reset, 0.0, current == previous, 0.0 if reset else 1.0)

    def process(self, rgba, *, force_reset=False):
        return self.finish(self.estimate(self.prepare(rgba, force_reset=force_reset)))


class FakeSession:
    def __init__(self):
        self.calls = []
        self.previous = None

    def process_frame(self, rgba, motion, timestamp, *, reset):
        self.calls.append((timestamp, reset))
        previous, self.previous = self.previous, rgba.copy()
        if reset or previous is None:
            return []
        return [((previous.astype(np.uint16) + rgba.astype(np.uint16)) // 2).astype(np.uint8)]


def make_stream(multiplier):
    stream = InterpolationStream(dict(width=2, height=2, frame_count=5, multiplier=multiplier), None)
    for i in range(stream.grid.bit_length() - 1):
        stage = DLSSGStage(FakeSession(), 2, 2, 1, detect_source_cuts=i == 0)
        stage.guides = FakeGuide(2, 2)
        stream.stages.append(stage)
    return stream


class InterpolationStagesTests(unittest.TestCase):
    def test_queued_stages_preserve_synchronous_output_and_reset_history(self):
        frames = []
        for rgb, alpha in [(10, 20), (20, 80), (200, 100), (30, 180), (40, 240)]:
            frame = np.full((2, 2, 4), rgb, dtype=np.uint8)
            frame[..., 3] = alpha
            frames.append(frame)
        for multiplier in (2, 3, 4, 8):
            with self.subTest(multiplier=multiplier):
                sync, queued = make_stream(multiplier), make_stream(multiplier)
                expected = [sync.push_rgba(frame.copy(), i, force_reset=i == 3)
                            for i, frame in enumerate(frames)]
                prepared = [queued.prepare_motion_rgba(frame.copy(), i, force_reset=i == 3)
                            for i, frame in enumerate(frames)]
                estimated = [queued.estimate_motion_rgba(value, i) for i, value in enumerate(prepared)]
                finished = [queued.finish_motion_rgba(value, i) for i, value in enumerate(estimated)]
                batches = [queued.generate_rgba(value, i) for i, value in enumerate(finished)]
                actual = [queued.assemble_rgba(value, i) for i, value in enumerate(batches)]
                self.assertEqual([cut for _, cut in actual], [False, False, True, True, False])
                self.assertEqual([s.session.calls for s in queued.stages],
                                 [s.session.calls for s in sync.stages])
                for (expected_items, expected_cut), (actual_items, actual_cut) in zip(expected, actual):
                    self.assertEqual(expected_cut, actual_cut)
                    self.assertEqual([x[0] for x in expected_items], [x[0] for x in actual_items])
                    for (_, want), (_, got) in zip(expected_items, actual_items):
                        if want is None:
                            self.assertIsNone(got)
                        else:
                            np.testing.assert_array_equal(want, got)
                self.assertEqual(finished[-1][0].frame.segment, 2)

    def test_rgb_consumer_skips_alpha_without_changing_slots_or_rgb(self):
        for multiplier in (2, 3, 4, 8):
            with self.subTest(multiplier=multiplier):
                rgba_stream, rgb_stream = make_stream(multiplier), make_stream(multiplier)
                rgb_stream.preserve_alpha = False
                for index, (rgb, alpha) in enumerate(((10, 20), (20, 80), (200, 100), (30, 180), (40, 240))):
                    frame = np.full((2, 2, 4), rgb, dtype=np.uint8)
                    frame[..., 3] = alpha
                    expected, expected_cut = rgba_stream.push_rgba(frame.copy(), index, force_reset=index == 3)
                    actual, actual_cut = rgb_stream.push_rgba(frame.copy(), index, force_reset=index == 3)
                    self.assertEqual((actual_cut, [x[0] for x in actual]),
                                     (expected_cut, [x[0] for x in expected]))
                    self.assertIsNone(rgb_stream.previous_alpha)
                    for (_, want), (_, got) in zip(expected, actual):
                        if want is None:
                            self.assertIsNone(got)
                        else:
                            np.testing.assert_array_equal(want[..., :3], got[..., :3])
                self.assertEqual([s.session.calls for s in rgba_stream.stages],
                                 [s.session.calls for s in rgb_stream.stages])
    def test_stage_rejects_out_of_order_and_wrong_carriers(self):
        stream = make_stream(2)
        frame = np.zeros((2, 2, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            stream.prepare_motion_rgba(frame, 1)
        first = stream.prepare_motion_rgba(frame, 0)
        with self.assertRaises(ValueError):
            stream.estimate_motion_rgba(first, 1)
        estimated = stream.estimate_motion_rgba(first, 0)
        finished = stream.finish_motion_rgba(estimated, 0)
        batch = stream.generate_rgba(finished, 0)
        with self.assertRaises(ValueError):
            stream.assemble_rgba(batch, 1)
        self.assertEqual(stream.assemble_rgba(batch, 0), ([], False))


if __name__ == '__main__':
    unittest.main()
