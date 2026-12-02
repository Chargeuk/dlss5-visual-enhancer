import unittest

import cv2
import numpy as np

from src.core.runtime import NativeDLSSFrameSession


class HostStabilizationTimingsTests(unittest.TestCase):
    def make_session(self):
        session = NativeDLSSFrameSession.__new__(NativeDLSSFrameSession)
        session._host_stabilizer_enabled = True
        session._input_float = np.full((64, 64, 3), 0.5, dtype=np.float32)
        session._output_float = session._input_float.copy()
        session._host_previous_source = None
        session._host_previous_gray = None
        session._host_previous_residual = None
        session._host_stabilized_frames = 0
        session._shimmer_suppression = 0.7
        session._host_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        session._host_grid_y, session._host_grid_x = np.mgrid[0:64, 0:64].astype(np.float32)
        keys = ("grayscale", "flow", "warp", "confidence", "neighborhood", "blend")
        session.process_timings = {f"host_{key}_seconds": 0.0 for key in keys}
        session.process_timings.update(optical_flow_seconds=0.0, stabilization_seconds=0.0)
        return session

    def test_breakdown_preserves_existing_aggregate_counters(self):
        session = self.make_session()
        keys = ("grayscale", "flow", "warp", "confidence", "neighborhood", "blend")
        session._stabilize_host_composition(reset=True)
        session._stabilize_host_composition(reset=False)
        self.assertEqual(session._host_stabilized_frames, 1)
        for key in keys:
            self.assertGreaterEqual(session.process_timings[f"host_{key}_seconds"], 0.0)
        self.assertGreaterEqual(session.process_timings["optical_flow_seconds"],
                                session.process_timings["host_flow_seconds"])
        self.assertGreaterEqual(session.process_timings["stabilization_seconds"],
                                session.process_timings["host_blend_seconds"])


    def test_cached_gray_matches_recomputed_output_across_cuts(self):
        cached, baseline = self.make_session(), self.make_session()
        rng = np.random.default_rng(19)
        for reset in (True, False, False, True, False):
            source = rng.random((64, 64, 3), dtype=np.float32)
            rendered = np.clip(source + rng.normal(0, .02, source.shape).astype(np.float32), 0, 1)
            for session in (cached, baseline):
                session._input_float[:] = source
                session._output_float[:] = rendered
            baseline._host_previous_gray = None
            cached._stabilize_host_composition(reset=reset)
            baseline._stabilize_host_composition(reset=reset)
            np.testing.assert_array_equal(cached._output_float, baseline._output_float)
            np.testing.assert_array_equal(cached._host_previous_gray, baseline._host_previous_gray)


if __name__ == "__main__":
    unittest.main()
