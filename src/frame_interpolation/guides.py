from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..core import app_log


@dataclass(slots=True)
class Guide:
    motion: np.ndarray
    reset: bool
    scene_score: float
    duplicate: bool
    confidence: float


class DLSSGGuideGenerator:
    """CUDA-free guide estimation; it never creates an image frame."""

    def __init__(self, width: int, height: int, flow_width: int = 640, *, gpu_motion: bool = False) -> None:
        self.width = width
        self.height = height
        scale = min(1.0, flow_width / max(1, width))
        self.flow_width = max(64, int(round(width * scale / 2) * 2))
        self.flow_height = max(64, int(round(height * scale / 2) * 2))
        self.previous: np.ndarray | None = None
        self.zero = np.zeros((height, width, 2), dtype=np.float16)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow.setUseSpatialPropagation(True)
        self.flow.setFinestScale(1)
        self.motion_backend = "opencv_cpu"
        self.motion_fallback_reason = None
        if gpu_motion:
            try:
                if not cv2.ocl.haveOpenCL():
                    raise RuntimeError("OpenCV OpenCL is unavailable")
                cv2.ocl.setUseOpenCL(True)
                device = cv2.ocl.Device.getDefault()
                if not cv2.ocl.useOpenCL() or not (device.type() & cv2.ocl.DEVICE_TYPE_GPU):
                    raise RuntimeError("OpenCV OpenCL GPU device is unavailable")
                if self.flow.getPatchSize() != 8 or not self.flow.getUseSpatialPropagation():
                    raise RuntimeError("DIS settings are not eligible for OpenCL dispatch")
                self.motion_backend = "opencv_opencl"
                app_log.info("frame-interp", f"OpenCV DIS OpenCL selected device={device.name()}; "
                             "OpenCV may internally fall back per operation")
            except Exception as exc:
                self._fallback(exc)

    def _fallback(self, exc):
        self.motion_backend = "opencv_cpu"
        self.motion_fallback_reason = str(exc) or type(exc).__name__
        app_log.info("frame-interp", f"OpenCV DIS CPU fallback: {self.motion_fallback_reason}")

    def _calculate(self, current):
        if self.motion_backend == "opencv_opencl":
            try:
                # OpenCL state is thread-local; preparation runs on its own owner.
                cv2.ocl.setUseOpenCL(True)
                device = cv2.ocl.Device.getDefault()
                if not cv2.ocl.useOpenCL() or not (device.type() & cv2.ocl.DEVICE_TYPE_GPU):
                    raise RuntimeError("OpenCV OpenCL GPU device unavailable on guide worker")
                # An empty UMat selects the DIS OpenCL path without seeding an
                # initial flow estimate. Resize there before the single download.
                vectors = self.flow.calc(current, self.previous, cv2.UMat())
                vectors = cv2.resize(vectors, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                return vectors.get()
            except Exception as exc:
                self._fallback(exc)
        vectors = self.flow.calc(current, self.previous, None)
        return cv2.resize(vectors, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    def _gray(self, rgba: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
        return cv2.resize(gray, (self.flow_width, self.flow_height), interpolation=cv2.INTER_AREA)

    def process(self, rgba: np.ndarray, *, force_reset: bool = False) -> Guide:
        current = self._gray(rgba)
        if self.previous is None:
            guide = Guide(self.zero, True, 1.0, False, 0.0)
        else:
            difference = cv2.absdiff(current, self.previous)
            score = float(np.mean(difference)) / 255.0
            duplicate = score < 0.0005
            reset = force_reset or score > 0.24
            if reset or duplicate:
                vectors = self.zero
                confidence = 1.0 if duplicate else 0.0
            else:
                calculated = self._calculate(current)
                calculated[..., 0] *= self.width / self.flow_width
                calculated[..., 1] *= self.height / self.flow_height
                # Reducing an HÃ—WÃ—2 boolean array along its tiny last axis is
                # expensive. These two channel checks produce the same mask.
                finite = np.isfinite(calculated[..., 0])
                np.logical_and(finite, np.isfinite(calculated[..., 1]), out=finite)
                confidence = float(np.mean(finite))
                if confidence < 1.0:
                    calculated[~finite] = 0
                reset = confidence < 0.98
                vectors = self.zero if reset else np.ascontiguousarray(calculated.astype(np.float16))
            guide = Guide(vectors, reset, score, duplicate, confidence)
        self.previous = current
        return guide
