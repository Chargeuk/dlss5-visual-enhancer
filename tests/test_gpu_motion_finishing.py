import unittest
from contextlib import nullcontext
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from src.frame_interpolation.guides import DLSSGGuideGenerator, EstimatedGuide, FinalizedFlow
from src.frame_interpolation.opencl_motion import OpenCLMotionFinisher


class GPUFinishingTests(unittest.TestCase):
    def test_opencl_matches_cpu_rounding_scaling_and_nonfinite_repair(self):
        if not cv2.ocl.haveOpenCL():
            self.skipTest("OpenCV OpenCL unavailable")
        cv2.ocl.setUseOpenCL(True)
        if not cv2.ocl.useOpenCL() or not (cv2.ocl.Device.getDefault().type() & cv2.ocl.DEVICE_TYPE_GPU):
            self.skipTest("OpenCV OpenCL GPU unavailable")
        try:
            finisher = OpenCLMotionFinisher()
        except (OSError, RuntimeError) as exc:
            self.skipTest(f"OpenCL finishing unsupported: {exc}")
        flow = np.random.default_rng(9).uniform(-100, 100, (64, 128, 2)).astype(np.float32)
        flow[0, 0] = (np.nan, 1)
        flow[0, 1] = (1, np.inf)
        flow[0, 2] = (np.finfo(np.float32).max, 0)
        flow[0, 3] = (1.00048828125, -1.00048828125)
        with np.errstate(over='ignore', invalid='ignore'):
            scaled = flow.copy()
            scaled[..., 0] *= 2
            scaled[..., 1] *= 1
            finite = np.isfinite(scaled).all(axis=2)
            scaled[~finite] = 0
            expected = scaled.astype(np.float16)
            try:
                actual, confidence = finisher.finish(cv2.UMat(flow), 128, 64, 2, 1, lambda _: nullcontext())
            finally:
                finisher.close()
        self.assertEqual(confidence, float(np.mean(finite)))
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    def test_gpu_carrier_obeys_confidence_threshold(self):
        gen = DLSSGGuideGenerator(64, 64)
        frame = np.zeros((64, 64, 4), dtype=np.uint8)
        gen.prepare(frame)
        prepared = gen.prepare(frame + 1)
        pixels = np.ones((64, 64, 2), dtype=np.float16)
        for confidence in (0.98, 0.979):
            guide = gen.finish(EstimatedGuide(prepared, FinalizedFlow(pixels, confidence)))
            self.assertEqual(guide.reset, confidence < 0.98)
            self.assertEqual(guide.confidence, confidence)
            self.assertTrue(np.all(guide.motion == (0 if confidence < 0.98 else 1)))

    def test_finisher_failure_uses_original_float_flow(self):
        gen = DLSSGGuideGenerator(64, 64)
        gen.motion_backend = 'opencv_opencl'
        flow = np.full((64, 64, 2), 0.25, dtype=np.float32)
        gen.flow = type('Flow', (), {'calc': lambda *args: object()})()
        resized = type('Resized', (), {'get': lambda self: flow.copy()})()
        ocl = SimpleNamespace(setUseOpenCL=lambda enabled: None, useOpenCL=lambda: True,
                              DEVICE_TYPE_GPU=4, Device=SimpleNamespace(
                                  getDefault=lambda: SimpleNamespace(type=lambda: 4)))
        with patch('src.frame_interpolation.guides.cv2.ocl', ocl), \
             patch('src.frame_interpolation.guides.cv2.resize', return_value=resized), \
             patch('src.frame_interpolation.guides.OpenCLMotionFinisher', side_effect=RuntimeError('compiler failed')):
            np.testing.assert_array_equal(gen._calculate(flow, flow), flow)
            self.assertTrue(gen._finisher_disabled)
            self.assertEqual(gen.motion_backend, 'opencv_opencl')


if __name__ == '__main__':
    unittest.main()
