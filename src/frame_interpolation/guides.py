from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import threading
from typing import NamedTuple

import cv2
import numpy as np

from ..core import app_log
from .opencl_motion import OpenCLMotionFinisher


@dataclass(slots=True)
class Guide:
    motion: np.ndarray
    reset: bool
    scene_score: float
    duplicate: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class PreparedGuide:
    current: np.ndarray
    previous: np.ndarray | None
    scene_score: float
    reset: bool
    duplicate: bool


class FinalizedFlow(NamedTuple):
    motion: np.ndarray
    confidence: float


@dataclass(frozen=True, slots=True)
class EstimatedGuide:
    prepared: PreparedGuide
    flow: np.ndarray | FinalizedFlow | None


class DLSSGGuideGenerator:
    """CUDA-free guide estimation; it never creates an image frame."""

    def __init__(self, width: int, height: int, flow_width: int = 640, *, gpu_motion: bool = False) -> None:
        self.width = width
        self.height = height
        scale = min(1.0, flow_width / max(1, width))
        self.flow_width = max(64, int(round(width * scale / 2) * 2))
        self.flow_height = max(64, int(round(height * scale / 2) * 2))
        self.previous: np.ndarray | None = None
        self.timings = None
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.flow.setUseSpatialPropagation(True)
        self.flow.setFinestScale(1)
        self.motion_backend = "opencv_cpu"
        self.motion_fallback_reason = None
        self._finisher_local = threading.local()
        self._finisher_disabled = False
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

    def _measure(self, name):
        return self.timings.measure("interpolation_motion_" + name) if self.timings is not None else nullcontext()

    def _fallback(self, exc):
        self.motion_backend = "opencv_cpu"
        self.motion_fallback_reason = str(exc) or type(exc).__name__
        app_log.info("frame-interp", f"OpenCV DIS CPU fallback: {self.motion_fallback_reason}")

    def _calculate(self, current, previous=None):
        # The optional argument preserves the old private helper for callers that
        # exercise backend fallback directly; staged work always supplies a pair.
        if previous is None:
            previous = self.previous
        if self.motion_backend == "opencv_opencl":
            try:
                # OpenCL state is thread-local. These timings measure host calls;
                # the download may include synchronization of earlier GPU work.
                cv2.ocl.setUseOpenCL(True)
                device = cv2.ocl.Device.getDefault()
                if not cv2.ocl.useOpenCL() or not (device.type() & cv2.ocl.DEVICE_TYPE_GPU):
                    raise RuntimeError("OpenCV OpenCL GPU device unavailable on guide worker")
                with self._measure("estimate"):
                    vectors = self.flow.calc(current, previous, cv2.UMat())
                with self._measure("resize"):
                    vectors = cv2.resize(vectors, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                if not self._finisher_disabled:
                    try:
                        finisher = getattr(self._finisher_local, "finisher", None)
                        if finisher is None:
                            finisher = OpenCLMotionFinisher()
                            self._finisher_local.finisher = finisher
                            app_log.info("frame-interp", "Motion finishing backend=opencv_opencl (estimate worker)")
                        motion, confidence = finisher.finish(
                            vectors, self.width, self.height,
                            self.width / self.flow_width, self.height / self.flow_height, self._measure)
                        # Count completed downloads, not just enqueues.
                        with self._measure("gpu_finish_success"):
                            pass
                        return FinalizedFlow(motion, confidence)
                    except Exception as exc:
                        self._finisher_disabled = True
                        finisher = getattr(self._finisher_local, "finisher", None)
                        if finisher is not None:
                            finisher.close()
                            self._finisher_local.finisher = None
                        app_log.info("frame-interp", f"Motion finishing backend=cpu fallback: {exc}")
                with self._measure("gpu_finish_fallback_download"):
                    with self._measure("download"):
                        return vectors.get()
            except Exception as exc:
                self._fallback(exc)
        with self._measure("estimate"):
            vectors = self.flow.calc(current, previous, None)
        with self._measure("resize"):
            return cv2.resize(vectors, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    def _gray(self, rgba: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
        return cv2.resize(gray, (self.flow_width, self.flow_height), interpolation=cv2.INTER_AREA)

    def prepare(self, rgba: np.ndarray, *, force_reset: bool = False) -> PreparedGuide:
        with self._measure("grayscale"):
            current = np.array(self._gray(rgba), copy=True, order="C")
            current.setflags(write=False)
        with self._measure("scene_check"):
            previous = self.previous
            if previous is None:
                score, duplicate, reset = 1.0, False, True
            else:
                difference = cv2.absdiff(current, previous)
                score = float(np.mean(difference)) / 255.0
                duplicate = score < 0.0005
                reset = force_reset or score > 0.24
            # Only the preparation owner advances this history. In-flight pairs
            # keep immutable arrays alive even when preparation moves ahead.
            self.previous = current
        return PreparedGuide(current, previous, score, reset, duplicate)

    def estimate(self, prepared: PreparedGuide) -> EstimatedGuide:
        if prepared.previous is None or prepared.reset or prepared.duplicate:
            return EstimatedGuide(prepared, None)
        flow = self._calculate(prepared.current, prepared.previous)
        return EstimatedGuide(prepared, flow if isinstance(flow, FinalizedFlow) else np.array(flow, copy=True, order="C"))

    def finish(self, estimated: EstimatedGuide) -> Guide:
        with self._measure("finish"):
            prepared = estimated.prepared
            reset = prepared.reset
            if estimated.flow is None:
                vectors = np.zeros((self.height, self.width, 2), dtype=np.float16)
                confidence = 1.0 if prepared.duplicate else 0.0
            elif isinstance(estimated.flow, FinalizedFlow):
                confidence = estimated.flow.confidence
                reset = confidence < 0.98
                vectors = (np.zeros((self.height, self.width, 2), dtype=np.float16) if reset
                           else estimated.flow.motion)
            else:
                # Keep the estimated flow owned by its carrier; finishing can run
                # independently without mutating shared or reusable storage.
                calculated = estimated.flow.copy()
                calculated[..., 0] *= self.width / self.flow_width
                calculated[..., 1] *= self.height / self.flow_height
                finite = np.isfinite(calculated[..., 0])
                np.logical_and(finite, np.isfinite(calculated[..., 1]), out=finite)
                confidence = float(np.mean(finite))
                if confidence < 1.0:
                    calculated[~finite] = 0
                reset = confidence < 0.98
                vectors = (np.zeros((self.height, self.width, 2), dtype=np.float16) if reset
                           else np.ascontiguousarray(calculated.astype(np.float16)))
            return Guide(vectors, reset, prepared.scene_score, prepared.duplicate, confidence)

    def process(self, rgba: np.ndarray, *, force_reset: bool = False) -> Guide:
        return self.finish(self.estimate(self.prepare(rgba, force_reset=force_reset)))
