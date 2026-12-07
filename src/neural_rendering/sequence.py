"""Lossless, bounded frame transport around upstream temporal rendering."""
from __future__ import annotations

import asyncio
import io
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from contextlib import ExitStack, contextmanager, suppress

import anyio
import cv2
import numpy as np
from PIL import Image, ImageOps
from starlette.websockets import WebSocket, WebSocketDisconnect

from ..core import app_log
from ..core.gpu_selection import resolve_runtime_ai_gpu
from ..core.iterations import validate_iterations
from .image.batch import _validate_options as validate_image_options, convert_images
from .image.models import ImageConversionOptions, NO_SAVE
from ..upscale.image.models import ImageUpscaleOptions
from ..upscale.image.processor import upscale_image
from ..core.jobs import Cancelled, JobController, queued_socket_job
from ..core.runtime import DLSSFrameSession, prepare_runtime, resolve_native_settings, resolve_upscaling_mode, verify_feature_18
from ..core.neural_worker import WorkerLost, RECOVERY_CODE, RemoteFrameSession, FrameTicket
from ..settings.storage import processing_gpu_settings
from ..upscale.image.processor import srgb_to_worker, worker_to_srgb
from ..upscale.video.models import UpscaleOptions
from ..upscale.video.native import RTXVideoSession, probe_capabilities
from .direct_output import DirectOutput
from .video.guides import TemporalGuideGenerator
from .video.models import ConversionOptions
from ..frame_interpolation.stream import InterpolationStream, MotionSource, GeneratedBatch
from ..frame_interpolation.processor import PreparedFrame, TimedFrame
from ..frame_interpolation.guides import Guide, PreparedGuide, EstimatedGuide

CHUNK_BYTES = 256 * 1024
MAX_UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024
IDLE_TIMEOUT = 120
_PNG_DECODE_WORKERS = 4
_FINAL_RESIZE_WORKERS = 4
_DIRECT_JPEG_WORKERS = 3
_DIRECT_JPEG_WINDOW = 4
NEURAL_PARAMETERS = {
    "nr_passes", "nr_style", "nr_intensity", "local_tone_strength",
    "local_structure_strength", "skin_structure_strength", "automatic_mask",
    "nr_color_strength", "tone_preservation", "face_skin_protection",
    "grain_preservation", "shimmer_suppression",
}



class _SequenceTimings:
    """Bounded wall-clock aggregates; no GPU synchronization or per-frame logging."""
    def __init__(self):
        self.started = time.perf_counter()
        self.job = uuid.uuid4().hex[:10]
        self.stages = {}
        self._stages_lock = threading.Lock()
        self.worker_timings = {}
        self.received = self.processed = self.sent = 0
        self.input_bytes = self.output_bytes = 0
        self.input_format = "png"
        self.expected_input = self.expected_output = 0
        self.first_output = None
        self.queue_started = None
        self.queue_finished = False
        self.status = "error"

    @contextmanager
    def measure(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, time.perf_counter() - started)

    def record(self, name, duration):
        with self._stages_lock:
            count, total, maximum = self.stages.get(name, (0, 0.0, 0.0))
            self.stages[name] = (count + 1, total + duration, max(maximum, duration))

    def log(self, text):
        # Logging must never interfere with job processing or resource release.
        with suppress(Exception):
            app_log.info("vts-sequence", f"id={self.job} {text}")

    def snapshot_neural(self, neural):
        with suppress(Exception):
            timings = getattr(neural, "process_timings", None)
            if not isinstance(timings, dict):
                return
            for key in ("evaluation_wait_seconds", "input_transfer_seconds", "output_transfer_seconds",
                        "input_conversion_seconds", "output_conversion_seconds", "ipc_seconds", "native_wall_seconds", "optical_flow_seconds",
                        "stabilization_seconds", "slot_wait_seconds", "command_write_seconds", "reply_wait_seconds",
                        "gpu_pack_seconds", "gpu_pack_success_count", "gpu_pack_fallback_count",
                        "gpu_pack_download_bytes", "gpu_float_download_bytes",
                        *(f"host_{name}_seconds" for name in
                        ("grayscale", "flow", "warp", "confidence", "neighborhood", "blend"))):
                value = timings.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    self.worker_timings[key] = float(value)

    def summary(self):
        self.log(f"end status={self.status} wall_s={time.perf_counter()-self.started:.3f} "
                 f"received={self.received}/{self.expected_input} processed={self.processed} "
                 f"sent={self.sent}/{self.expected_output} {self.input_format}_in_bytes={self.input_bytes} "
                 f"png_out_bytes={self.output_bytes} first_output_s="
                 f"{self.first_output if self.first_output is not None else 'none'}")
        # The stage totals are cumulative wall times; stages can overlap with socket receiving.
        groups = (("queue", "open", "input_wait", "cleanup"),
                  ("png_decode", "raw_prepare", "input_prepare", "guides", "host_grayscale", "host_flow"),
                  ("vsr_convert", "vsr_native", "neural_worker"),
                  ("vsr_output_lut", "vsr_output_numpy"),
                  ("interpolation", "interpolation_guide_prepare", "interpolation_native_round_trip",
                   "interpolation_output_assembly", "final_resize", "png_encode", "output_send"),
                  ("neural_prepare", "neural_evaluate", "neural_finish"),
                  ("interpolation_motion_grayscale", "interpolation_motion_scene_check"),
                  ("interpolation_motion_estimate", "interpolation_motion_resize"),
                  ("interpolation_motion_download", "interpolation_motion_finish"),
                  ("interpolation_motion_gpu_finish_kernel", "interpolation_motion_gpu_finish_download"),
                  ("interpolation_motion_gpu_finish_success", "interpolation_motion_gpu_finish_fallback_download"),
                  ("interpolation_native_pipe_write", "interpolation_native_reply_wait"),
                  ("interpolation_native_result_read",),
                  ("interpolation_motion_prepare_worker", "interpolation_motion_estimate_worker"),
                  ("interpolation_motion_finish_worker", "interpolation_generate_worker"),
                  ("interpolation_assemble_worker",))
        if 'direct_encode' in self.stages or 'direct_write' in self.stages:
            groups += (("direct_prepare", "direct_encode", "direct_write", "direct_job_dispatch_to_write"),)
        for names in groups:
            fields = []
            for name in names:
                count, total, maximum = self.stages.get(name, (0, 0.0, 0.0))
                fields.append(f"{name}={total:.3f}/{count}/{maximum:.3f}")
            self.log("stage_wall_s=total/count/max " + " ".join(fields))
        if self.worker_timings:
            aliases = (("evaluation_wait_seconds", "eval_wait"), ("input_transfer_seconds", "in_transfer"),
                       ("output_transfer_seconds", "out_transfer"), ("input_conversion_seconds", "in_convert"),
                       ("output_conversion_seconds", "out_convert"), ("ipc_seconds", "ipc_wall"),
                       ("native_wall_seconds", "native_wall"), ("optical_flow_seconds", "flow"),
                       ("stabilization_seconds", "stabilize"),
                       *((f"host_{name}_seconds", f"host_{name}") for name in
                         ("grayscale", "flow", "warp", "confidence", "neighborhood", "blend")))
            fields = [f"{label}={self.worker_timings[key]:.3f}" for key, label in aliases if key in self.worker_timings]
            self.log("neural_reported_s " + " ".join(fields))
            if "gpu_pack_seconds" in self.worker_timings:
                t = self.worker_timings
                self.log(f"neural_gpu_pack seconds={t['gpu_pack_seconds']:.3f} "
                         f"success={int(t.get('gpu_pack_success_count', 0))} fallback={int(t.get('gpu_pack_fallback_count', 0))} "
                         f"packed_bytes={int(t.get('gpu_pack_download_bytes', 0))} float_bytes={int(t.get('gpu_float_download_bytes', 0))}")
            handoff = (("slot_wait_seconds", "slot_wait"), ("command_write_seconds", "command_write"),
                       ("reply_wait_seconds", "reply_wait"))
            fields = [f"{label}={self.worker_timings[key]:.3f}" for key, label in handoff if key in self.worker_timings]
            if fields:
                self.log("neural_handoff_s " + " ".join(fields))



class _FrameBudget:
    """Reserve one conservative whole-origin allowance until every output is sent.

    This bounds Python-owned frame representations independent of clip length. It
    is an admission estimate, not a measurement of allocator use. Native/GPU
    scratch and driver allocations are separate and still need device-specific
    capacity validation; history is reserved until the native sessions close.
    """
    DEFAULT_FRAME_LIMIT = 10

    def __init__(self, setup, multiplier):
        input_pixels = setup["width"] * setup["height"]
        processing = _processing_size(setup)
        output_pixels = setup["target_width"] * setup["target_height"]
        if setup.get("downscale_after_merserk", False):
            output_pixels = max(setup["width"], setup["target_width"], processing[0]) * max(setup["height"], setup["target_height"], processing[1])
        grid = 8 if multiplier == 3 else multiplier
        levels = (grid.bit_length() - 1) if multiplier > 1 else 0
        max_png = input_pixels * 8 + 1024 * 1024
        # Includes encoded input copies, PNG/PIL/NumPy conversion buffers,
        # VSR conversion temporaries, generated RGBA frames and an output PNG.
        # The generous coefficients also cover temporary arrays during a cascade.
        self.per_frame_bytes = (3 * max_png + 128 * input_pixels + 24 * output_pixels
                                + (256 + 64 * grid) * output_pixels + 2 * 1024 * 1024)
        # Persistent source/guide state and each interpolation stage's history
        # remain charged independently of a particular input's lifetime.
        self.history_bytes = 32 * input_pixels + (81 + 64 * levels) * output_pixels
        # Three leased neural shared-memory slots persist for the session.
        if setup.get("enable_neural_rendering", True):
            self.history_bytes += 99 * output_pixels
        if multiplier > 1:
            self.per_frame_bytes += 24 * output_pixels
        self.frame_limit = setup.get("frame_limit", self.DEFAULT_FRAME_LIMIT)
        self.limit_bytes = (self.history_bytes + self.frame_limit * self.per_frame_bytes
                            if self.frame_limit else None)
        self.frames = self.peak_frames = 0
        self.peak_bytes = self.history_bytes
        # Zero removes only the global origin ceiling; stage queues still bound handoffs.
        self._credits = asyncio.BoundedSemaphore(self.frame_limit) if self.frame_limit else None

    async def acquire(self):
        if self._credits is not None:
            await self._credits.acquire()
        self.frames += 1
        self.peak_frames = max(self.peak_frames, self.frames)
        self.peak_bytes = max(self.peak_bytes, self.history_bytes + self.frames * self.per_frame_bytes)

    def release(self):
        if self.frames <= 0:
            raise RuntimeError("Frame reservation released twice.")
        self.frames -= 1
        if self._credits is not None:
            self._credits.release()




def _queued_bytes(value, seen=None):
    """Logical bytes represented by queued payloads, without traversing pixels."""
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, (PreparedFrame, TimedFrame, Guide, PreparedGuide, EstimatedGuide, MotionSource, GeneratedBatch, FrameTicket)):
        return sum(_queued_bytes(getattr(value, name), seen) for name in value.__dataclass_fields__)
    if isinstance(value, (tuple, list, deque)):
        return sum(_queued_bytes(part, seen) for part in value)
    return 0


class _QueueTotals:
    def __init__(self):
        self.items = self.bytes = self.peak_items = self.peak_bytes = 0

    def change(self, items, size):
        self.items += items
        self.bytes += size
        self.peak_items = max(self.peak_items, self.items)
        self.peak_bytes = max(self.peak_bytes, self.bytes)


class _MeasuredQueue(asyncio.Queue):
    """Single-item handoff with observed logical bytes and cumulative waits."""
    def __init__(self, name, totals):
        super().__init__(maxsize=1)
        self.name, self.totals = name, totals
        self.bytes = self.peak_bytes = self.peak_items = 0
        self.put_wait = self.get_wait = 0.0
        self.put_count = self.get_count = 0

    def _put(self, item):
        super()._put(item)
        if item is not None:
            size = _queued_bytes(item)
            self.bytes += size
            self.totals.change(1, size)
            self.peak_items = max(self.peak_items, self.qsize())
            self.peak_bytes = max(self.peak_bytes, self.bytes)

    def _get(self):
        item = super()._get()
        if item is not None:
            size = _queued_bytes(item)
            self.bytes -= size
            self.totals.change(-1, -size)
        return item

    async def put(self, item):
        started = time.perf_counter()
        try:
            return await super().put(item)
        finally:
            self.put_wait += time.perf_counter() - started
            self.put_count += 1

    async def get(self):
        started = time.perf_counter()
        try:
            return await super().get()
        finally:
            self.get_wait += time.perf_counter() - started
            self.get_count += 1


class _OriginCredit:
    """One idempotent origin reservation shared by its streamed outputs."""
    def __init__(self, budget):
        self.budget = budget
        self.released = False

    def release(self):
        if not self.released:
            self.released = True
            self.budget.release()


def _processing_size(setup):
    source = (setup["width"], setup["height"])
    target = (setup["target_width"], setup["target_height"])
    if not setup.get("downscale_after_merserk", False):
        return target
    if setup.get("downscale_crop", "disabled") == "disabled":
        return tuple(max(a, b) for a, b in zip(source, target))
    # Integer arithmetic keeps the cover size conservative without float rounding.
    numerator, denominator = 1, 1
    for n, d in ((target[0], source[0]), (target[1], source[1])):
        if n * denominator > numerator * d:
            numerator, denominator = n, d
    return tuple((side * numerator + denominator - 1) // denominator for side in source)


def validate_setup(value):
    if not isinstance(value, dict) or value.get("version") not in (1, 2, 3):
        raise ValueError("VTS temporal enhancement protocol version 1, 2 or 3 is required.")
    allowed = {"version", "width", "height", "target_width", "target_height", "frame_count",
               "channels", "enable_neural_rendering", "vsr_quality", "parameters", "timeout_seconds", "queue_status",
               "enable_frame_interpolation", "interpolation_multiplier", "gpu_stabilization", "gpu_interpolation_motion", "frame_limit",
               "downscale_after_merserk", "downscale_crop", "input_format", "upload_chunk_bytes", "independent_iterations"}
    if value["version"] == 3:
        allowed.add("direct_output")
        if "direct_output" not in value:
            raise ValueError("Protocol version 3 requires direct output settings.")
    if value.keys() - allowed:
        raise ValueError("Unknown sequence settings.")
    if value.get("input_format", "png") not in ("png", "raw"):
        raise ValueError("input_format must be png or raw.")
    upload_chunk_bytes = value.get("upload_chunk_bytes", CHUNK_BYTES)
    if isinstance(upload_chunk_bytes, bool) or not isinstance(upload_chunk_bytes, int) or not 1 <= upload_chunk_bytes <= MAX_UPLOAD_CHUNK_BYTES:
        raise ValueError(f"upload_chunk_bytes must be an integer from 1 to {MAX_UPLOAD_CHUNK_BYTES}.")
    frame_limit = value.get("frame_limit", _FrameBudget.DEFAULT_FRAME_LIMIT)
    if isinstance(frame_limit, bool) or not isinstance(frame_limit, int) or frame_limit < 0:
        raise ValueError("frame_limit must be a nonnegative integer.")
    if not isinstance(value.get("gpu_stabilization", False), bool):
        raise ValueError("gpu_stabilization must be a boolean.")
    if not isinstance(value.get("gpu_interpolation_motion", False), bool):
        raise ValueError("gpu_interpolation_motion must be a boolean.")
    enabled = value.get("enable_frame_interpolation", False)
    if not isinstance(enabled, bool):
        raise ValueError("enable_frame_interpolation must be a boolean.")
    if enabled:
        if value["version"] not in (2, 3):
            raise ValueError("Combined interpolation requires protocol version 2 or 3.")
        multiplier = value.get("interpolation_multiplier", 2)
        if isinstance(multiplier, bool) or not isinstance(multiplier, int) or multiplier not in (2, 3, 4, 8):
            raise ValueError("Choose a 2x, 3x, 4x or 8x interpolation multiplier.")
    if not isinstance(value.get("queue_status", False), bool):
        raise ValueError("queue_status must be a boolean.")
    for name in ("width", "height", "target_width", "target_height"):
        n = value.get(name)
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 16384:
            raise ValueError(f"{name} must be an integer from 1 to 16384.")
    for names in (("width", "height"), ("target_width", "target_height")):
        if value[names[0]] * value[names[1]] > 100_000_000:
            raise ValueError("Frames must not exceed 100 megapixels.")
    late_resize = value.get("downscale_after_merserk", False)
    if not isinstance(late_resize, bool):
        raise ValueError("downscale_after_merserk must be a boolean.")
    if value.get("downscale_crop", "disabled") not in ("disabled", "center"):
        raise ValueError("downscale_crop must be disabled or center.")
    if late_resize and not (value["target_width"] < value["width"] or value["target_height"] < value["height"]):
        raise ValueError("Final resizing requires at least one shrinking dimension.")
    processing = _processing_size(value)
    if max(processing) > 16384 or processing[0] * processing[1] > 100_000_000:
        raise ValueError("Processing frames exceed the size limit.")
    count = value.get("frame_count")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 0xFFFFFFFF:
        raise ValueError("frame_count must be a positive uint32.")
    if (value.get("channels") not in (3, 4) or
            (value.get("input_format") == "raw" and type(value.get("channels")) is not int)):
        raise ValueError("Frames must have 3 RGB or 4 RGBA channels.")
    if not isinstance(value.get("enable_neural_rendering", True), bool):
        raise ValueError("enable_neural_rendering must be a boolean.")
    timeout = value.get("timeout_seconds", 600)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not 1 <= timeout <= 86400:
        raise ValueError("timeout_seconds must be between 1 and 86400.")
    quality = value.get("vsr_quality", 4)
    if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 4:
        raise ValueError("vsr_quality must be between 1 and 4.")
    independent = "independent_iterations" in value
    if independent:
        iterations = value["independent_iterations"]
        if type(iterations) is not int:
            raise ValueError("independent_iterations must be an integer.")
        validate_iterations(iterations)
        if enabled or value.get("gpu_stabilization", False) or value.get("gpu_interpolation_motion", False):
            raise ValueError("Independent frames cannot use interpolation or GPU temporal processing.")
    params = value.get("parameters", {})
    allowed_params = (NEURAL_PARAMETERS - {"shimmer_suppression"}) | {"nr_gpu_mode"} if independent else NEURAL_PARAMETERS
    if not isinstance(params, dict) or params.keys() - allowed_params:
        raise ValueError("Unknown neural controls; outer iterations and HDR are not supported.")
    if value.get("enable_neural_rendering", True):
        sizes = processing
        if min(sizes) < 64 or max(sizes) > 7680 or min(sizes) > 4320:
            raise ValueError("Neural output must be at least 64 per side and fit within 7680 by 4320 (either orientation).")
        if independent:
            validate_image_options(ImageConversionOptions(iterations=value["independent_iterations"],
                target_width=processing[0], target_height=processing[1], output_format=NO_SAVE, **params))
        else:
            resolve_native_settings(ConversionOptions(**params))
    elif params:
        raise ValueError("Neural controls require neural rendering to be enabled.")
    return value


class EnhancementSequence:
    """One persistent VSR session and one neural history per ordered sequence."""

    def __init__(self, setup, controller):
        self.setup, self.controller = setup, controller
        self.size = (setup["width"], setup["height"])
        self.target = _processing_size(setup)
        self.final_target = (setup["target_width"], setup["target_height"])
        self.reduced = tuple(min(a, b) for a, b in zip(self.size, self.target))
        self.neural = self.vsr = self.guides = None
        self.next_index = 0
        self.pack_index = 0
        self.scene_cuts = 0
        self.stats = {}
        self.stabilization_backend = "disabled"
        self.stabilization_fallback_reason = None
        self._neural_kwargs = None
        self._flow_previous_gray = None
        self._flow_engine = None
        self._flow_next_index = 0
        self._flow_float = self._flow_rgb = self._flow_gray_a = self._flow_gray_b = None
        self._first_neural_done = threading.Event()
        self._socket_pipeline = False
        self._split_neural = False
        self._neural_prepare_index = 0
        self.timings = _SequenceTimings()

    def open(self):
        self.open_vsr()
        self.open_without_vsr()

    def open_vsr(self):
        self.gpu_uuid = processing_gpu_settings()[0]
        gpu_uuid = self.gpu_uuid
        if self.reduced != self.target:
            caps = probe_capabilities(gpu_uuid, controller=self.controller)
            self.vsr = RTXVideoSession(*self.reduced, *self.target,
                UpscaleOptions(ai_gpu_uuid=gpu_uuid, vsr_quality=self.setup.get("vsr_quality", 4)),
                1, caps, self.controller, timeout=self.setup.get("timeout_seconds", 600))

    def open_without_vsr(self):
        self.open_neural()
        self.open_after_neural()

    def open_after_neural(self):
        pass

    def open_neural(self):
        gpu_uuid = self.gpu_uuid
        if self.setup.get("enable_neural_rendering", True):
            prepared = prepare_runtime()
            gpu = resolve_runtime_ai_gpu(prepared.gpus, prepared.runtime_bundle, gpu_uuid)
            options = ConversionOptions(**self.setup.get("parameters", {}))
            factor, mode = resolve_upscaling_mode(1.0)
            self._neural_kwargs = dict(input_width=self.target[0], input_height=self.target[1],
                output_width=self.target[0], output_height=self.target[1],
                frame_count=self.setup["frame_count"], warmup_frames=0, factor=factor, mode=mode,
                native_settings=resolve_native_settings(options), gpu=gpu,
                runtime_bundle=prepared.runtime_bundle, controller=self.controller,
                recover_reset_frames=False, external_host_flow=True)
            self._split_neural = self._socket_pipeline and DLSSFrameSession is RemoteFrameSession
            if self._split_neural:
                self._neural_kwargs["pipelined_frames"] = True
            enabled = float(self._neural_kwargs["native_settings"].get("shimmer_suppression", 0.0)) > 0
            requested = enabled and self.setup.get("gpu_stabilization", False)
            if self._split_neural:
                # Shared XY slots are only needed by the external host stabilizer.
                self._neural_kwargs["external_host_flow"] = enabled and not requested
            self.stabilization_backend = ("native_gpu_residual" if requested else
                "host_final_composed_residual" if enabled else "disabled")
            if requested:
                self._neural_kwargs["gpu_stabilization"] = True
            try:
                self.neural = DLSSFrameSession(**self._neural_kwargs)
            except Exception as exc:
                if not requested or self.controller.cancel.is_set():
                    raise
                self._fallback_stabilization(exc)
            # Detect cuts from source frames, before model-created changes.
            self.guides = TemporalGuideGenerator(*self.reduced)

    def _fallback_stabilization(self, exc):
        # Only frame zero is replayable here; never splice two temporal histories.
        if self.neural is not None:
            with suppress(Exception):
                self.neural.abort()
            self.neural = None
        self._neural_kwargs.pop("gpu_stabilization", None)
        if self._split_neural:
            self._neural_kwargs["external_host_flow"] = True
        self.stabilization_fallback_reason = str(exc) or type(exc).__name__
        self.stabilization_backend = "host_final_composed_residual"
        self.timings.log(f"GPU stabilization unavailable; using host: {self.stabilization_fallback_reason}")
        self.neural = DLSSFrameSession(**self._neural_kwargs)

    def stabilization_info(self):
        info = {"stabilization_backend": self.stabilization_backend}
        if self.stabilization_fallback_reason:
            info["stabilization_fallback_reason"] = self.stabilization_fallback_reason
        return info

    def encode(self, rgba):
        with self.timings.measure("png_encode"):
            return encode_frame(rgba, self.setup["channels"])

    def push(self, encoded, index):
        rgba, cut = self.push_pixels(encoded, index)
        return self.encode(rgba), cut

    def push_pixels(self, encoded, index):
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        if index != self.next_index:
            raise ValueError("Input frames must arrive once, in sequence.")
        prepare = self.raw_prepare if self.setup.get("input_format", "png") == "raw" else self.decode_prepare
        return self.push_pixels_prepared(prepare(encoded), index)

    def decode_prepare(self, encoded):
        """Decode without changing temporal state; ordered handoff happens separately."""
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        mode = "RGBA" if self.setup["channels"] == 4 else "RGB"
        with ExitStack() as stack:
            with self.timings.measure("png_decode"):
                source = stack.enter_context(Image.open(io.BytesIO(encoded)))
                if source.format != "PNG" or source.size != self.size or source.mode != mode:
                    raise ValueError("Expected an 8-bit PNG with the negotiated dimensions and channels.")
                source.load()
            with self.timings.measure("input_prepare"):
                with source.convert("RGBA") as rgba_image:
                    if self.reduced != self.size:
                        with rgba_image.resize(self.reduced, Image.Resampling.LANCZOS) as reduced:
                            rgba = np.array(reduced, dtype=np.uint8)
                    else:
                        rgba = np.array(rgba_image, dtype=np.uint8)
        return rgba

    def raw_prepare(self, data):
        """Prepare negotiated raw pixels without invoking the PNG decoder."""
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        channels = self.setup["channels"]
        if len(data) != self.size[0] * self.size[1] * channels:
            raise ValueError("Invalid raw payload length.")
        with self.timings.measure("raw_prepare"):
            pixels = np.frombuffer(data, dtype=np.uint8).reshape(self.size[1], self.size[0], channels)
            with Image.fromarray(pixels, "RGBA" if channels == 4 else "RGB") as source:
                with source.convert("RGBA") as rgba_image:
                    if self.reduced != self.size:
                        with rgba_image.resize(self.reduced, Image.Resampling.LANCZOS) as reduced:
                            return np.array(reduced, dtype=np.uint8)
                    return np.array(rgba_image, dtype=np.uint8)

    def pack_prepared(self, rgba, index):
        """Advance ordered source guides and prepare VSR input on the CPU."""
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        if index != self.pack_index:
            raise ValueError("Input frames must arrive once, in sequence.")
        guide = None
        if self.guides is not None:
            with self.timings.measure("guides"):
                guide = self.guides.process(rgba)
        alpha = worker_input = None
        if self.vsr is not None:
            with self.timings.measure("vsr_convert"):
                alpha = rgba[..., 3].copy() if self.setup["channels"] == 4 else None
                worker_input = srgb_to_worker(rgba)
        self.pack_index += 1
        return rgba, guide, alpha, worker_input

    def push_pixels_prepared(self, rgba, index):
        return self.push_pixels_packed(self.pack_prepared(rgba, index), index)

    def run_vsr(self, packed, index):
        """Execute native VSR on its owning worker; conversion follows separately."""
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        rgba, guide, alpha, worker_input = packed
        worker_output = None
        if self.vsr is not None:
            with self.timings.measure("vsr_native"):
                worker_output = self.vsr.process_frame(worker_input)
        return rgba, guide, alpha, worker_output

    def push_pixels_packed(self, packed, index):
        return self.push_pixels_vsr(self.run_vsr(packed, index), index)

    def unpack_vsr(self, value, index):
        """Restore sRGB and alpha on the ordered CPU worker."""
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        rgba, guide, alpha, worker_output = value
        if worker_output is not None:
            with self.timings.measure("vsr_convert"):
                if type(worker_output) is bytearray:
                    rgba = worker_to_srgb(worker_output, *self.target, alpha, in_place=True,
                                          timings=self.timings)
                else:
                    rgba = worker_to_srgb(worker_output, *self.target, alpha)
        return rgba, guide

    def push_pixels_vsr(self, value, index):
        return self.push_pixels_unpacked(self.unpack_vsr(value, index), index)

    def prepare_flow(self, value, index):
        """Calculate ordered source motion on a bounded CPU owner before neural evaluation."""
        rgba, guide = value
        if index != self._flow_next_index:
            raise ValueError("Host flow frames must have consecutive indices.")
        self._flow_next_index += 1
        if self.neural is None or self.stabilization_backend == "disabled":
            return rgba, guide, None
        if index and self.setup.get("gpu_stabilization", False):
            while not self._first_neural_done.wait(.1):
                if self.controller.cancel.is_set():
                    raise Cancelled("Sequence stopped.")
        if index and self.stabilization_backend == "native_gpu_residual":
            self._flow_previous_gray = None
            return rgba, guide, None
        with self.timings.measure("host_grayscale"):
            if self._flow_float is None:
                self._flow_float = np.empty((*rgba.shape[:2], 3), np.float32)
                self._flow_rgb = np.empty((*rgba.shape[:2], 3), np.uint8)
                self._flow_gray_a = np.empty(rgba.shape[:2], np.uint8)
                self._flow_gray_b = np.empty_like(self._flow_gray_a)
            # Reuse scratch but preserve the original float32 conversion and truncation.
            np.multiply(rgba[..., :3], 1.0 / 255.0, out=self._flow_float, casting="unsafe")
            np.multiply(self._flow_float, 255.0, out=self._flow_float)
            np.clip(self._flow_float, 0.0, 255.0, out=self._flow_float)
            np.copyto(self._flow_rgb, self._flow_float, casting="unsafe")
            gray = self._flow_gray_b if self._flow_previous_gray is self._flow_gray_a else self._flow_gray_a
            cv2.cvtColor(self._flow_rgb, cv2.COLOR_RGB2GRAY, dst=gray)
        previous, self._flow_previous_gray = self._flow_previous_gray, gray
        flow = None
        if not guide.reset and previous is not None:
            if self._flow_engine is None:
                self._flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            with self.timings.measure("host_flow"):
                flow = self._flow_engine.calc(gray, previous, None)
        return rgba, guide, flow

    def push_pixels_unpacked(self, value, index):
        return self.run_neural(self.prepare_flow(value, index), index)

    def prepare_interpolation(self, value, index):
        return value

    def run_interpolation(self, value, index):
        return value

    def run_prepared_interpolation(self, value, index):
        return self.run_interpolation(value, index)

    def final_resize(self, value, index):
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        frames, cut = value
        combined = self.setup["version"] in (2, 3)
        if not combined:
            frames = [frames]
        resized = []
        for frame in frames:
            if self.controller.cancel.is_set():
                raise Cancelled("Sequence stopped.")
            with self.timings.measure("final_resize"):
                with Image.fromarray(frame) as image:
                    if self.setup.get("downscale_crop", "disabled") == "center":
                        # Crop the largest centered region at the final aspect ratio before resizing.
                        with ImageOps.fit(image, self.final_target, method=Image.Resampling.LANCZOS,
                                          centering=(0.5, 0.5)) as result:
                            resized.append(np.array(result, dtype=np.uint8))
                    else:
                        with image.resize(self.final_target, Image.Resampling.LANCZOS) as result:
                            resized.append(np.array(result, dtype=np.uint8))
        return (resized if combined else resized[0]), cut

    def push_neural(self, value, index):
        rgba, cut = value
        return self.encode(rgba), cut

    def run_neural(self, value, index):
        """Advance the ordered neural session on its owner thread."""
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        if index != self.next_index:
            raise ValueError("Input frames must arrive once, in sequence.")
        rgba, guide, motion = value if len(value) == 3 else (*value, None)
        if self.neural is not None:
            with self.timings.measure("neural_worker"):
                try:
                    result, _ = self.neural.process(index=index, rgba=rgba, reset=guide.reset, pts=index, motion=motion)
                    if index == 0:
                        verify_feature_18(self.neural.bridge_logs, self.neural.structured_status())
                except Exception as exc:
                    if self.stabilization_backend != "native_gpu_residual" or self.controller.cancel.is_set():
                        raise
                    if index:
                        raise RuntimeError("GPU stabilization failed after output began; restart the sequence from frame zero.") from exc
                    self._fallback_stabilization(exc)
                    result, _ = self.neural.process(index=index, rgba=rgba, reset=guide.reset, pts=index, motion=motion)
                    verify_feature_18(self.neural.bridge_logs, self.neural.structured_status())
                rgba = result
                if index == 0:
                    self._first_neural_done.set()
        cut = bool(index and guide is not None and guide.reset)
        self.scene_cuts += int(cut)
        self.next_index += 1
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        return rgba, cut

    def prepare_neural_split(self, value, index):
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        if index != self._neural_prepare_index:
            raise ValueError("Input frames must arrive once, in sequence.")
        rgba, guide, motion = value
        with self.timings.measure("neural_prepare"):
            ticket = self.neural.prepare_frame(index=index, rgba=rgba, reset=guide.reset, pts=index, motion=motion)
        self._neural_prepare_index += 1
        # Only frame zero can be replayed after GPU stabilization fallback.
        replay = value if index == 0 and self.stabilization_backend == "native_gpu_residual" else None
        return ticket, bool(index and guide.reset), replay

    def evaluate_neural_split(self, value, index):
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        if index != self.next_index:
            raise ValueError("Input frames must arrive once, in sequence.")
        ticket, cut, replay = value
        with self.timings.measure("neural_evaluate"):
            try:
                ticket = self.neural.evaluate_frame(ticket)
                if index == 0:
                    verify_feature_18(self.neural.bridge_logs, self.neural.structured_status())
            except Exception as exc:
                if self.stabilization_backend != "native_gpu_residual" or self.controller.cancel.is_set():
                    raise
                if index:
                    raise RuntimeError("GPU stabilization failed after output began; restart the sequence from frame zero.") from exc
                self._fallback_stabilization(exc)
                rgba, guide, motion = replay
                ticket = self.neural.prepare_frame(index=index, rgba=rgba, reset=guide.reset, pts=index, motion=motion)
                ticket = self.neural.evaluate_frame(ticket)
                verify_feature_18(self.neural.bridge_logs, self.neural.structured_status())
        if index == 0:
            self._first_neural_done.set()
        self.scene_cuts += int(cut)
        self.next_index += 1
        return ticket, cut

    def finish_neural_split(self, value, index):
        ticket, cut = value
        with self.timings.measure("neural_finish"):
            rgba, _ = self.neural.finish_frame(ticket)
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        return rgba, cut

    def close_without_vsr(self, *, abort=False):
        try:
            self.close_after_neural(abort=abort)
        finally:
            self.close_neural(abort=abort)

    def close_after_neural(self, *, abort=False):
        pass

    def close_neural(self, *, abort=False):
        try:
            if self.neural is not None:
                self.timings.snapshot_neural(self.neural)
                # Diagnostics must never prevent releasing native resources.
                with suppress(Exception):
                    self.stats.update({
                        "neural_evaluations": self.neural.diagnostics.feature_evaluations,
                        "temporal": self.neural.structured_status().get("temporal_stabilization", {}),
                    })
                    if self.stabilization_backend == "host_final_composed_residual":
                        # The existing aggregate now includes the flow stage on its CPU owner.
                        staged = sum(self.timings.stages.get(name, (0, 0.0, 0.0))[1]
                                     for name in ("host_grayscale", "host_flow"))
                        temporal = self.stats["temporal"]
                        base = self.timings.worker_timings.get("optical_flow_seconds", temporal.get("optical_flow_seconds", 0.0))
                        temporal["optical_flow_seconds"] = float(base) + staged
                if abort:
                    self.neural.abort()
                else:
                    self.neural.close()
        finally:
            self._first_neural_done.set()
            self._flow_previous_gray = self._flow_engine = None
            self._flow_float = self._flow_rgb = self._flow_gray_a = self._flow_gray_b = None
            self.neural = self.guides = None
            self.stats.update(frames=self.next_index, scene_cuts=self.scene_cuts)

    def close_vsr(self, *, abort=False):
        try:
            if self.vsr is not None:
                self.vsr.close(abort=abort)
        finally:
            self.stats["vsr_frames"] = self.vsr.completed_frames if self.vsr else 0
            self.vsr = None

    def close(self, *, abort=False):
        try:
            self.close_without_vsr(abort=abort)
        finally:
            self.close_vsr(abort=abort)


def encode_frame(rgba, channels):
    with Image.fromarray(rgba if channels == 4 else rgba[..., :3]) as image, io.BytesIO() as buffer:
        image.save(buffer, format="PNG", compress_level=1)
        return buffer.getvalue()


class CombinedEnhancementSequence(EnhancementSequence):
    """Enhance originals once, then interpolate them in the same queued job."""
    def __init__(self, setup, controller):
        super().__init__(setup, controller)
        self.interpolation = None
        self.previous = None
        self.output_frames = 0
        self.final_motion_info = None

    def open_after_neural(self):
        if self.setup.get("enable_frame_interpolation", False) and self.setup["frame_count"] > 1:
            self.interpolation = InterpolationStream(dict(width=self.target[0], height=self.target[1],
                frame_count=self.setup["frame_count"], multiplier=self.setup.get("interpolation_multiplier", 2),
                gpu_interpolation_motion=self.setup.get("gpu_interpolation_motion", False),
                preserve_alpha=self.setup["channels"] == 4),
                self.controller)
            self.interpolation.open()
            self.interpolation.timings = self.timings
            for stage in self.interpolation.stages:
                stage.timings = self.timings

    def push_frames(self, encoded, index):
        rgba, cut = self.push_pixels(encoded, index)
        return self._interpolate_frames(rgba, index, cut)

    def prepare_interpolation(self, value, index):
        rgba, cut = value
        if self.interpolation is None:
            return value, None
        return value, self.interpolation.prepare_rgba(rgba, index, force_reset=cut)

    def run_interpolation(self, value, index):
        rgba, cut = value
        return self._interpolate_frames(rgba, index, cut)

    def run_prepared_interpolation(self, value, index):
        (rgba, cut), prepared = value
        return self._interpolate_frames(rgba, index, cut, prepared=prepared)

    def push_frames_neural(self, value, index):
        rgba, cut = value
        return self._interpolate_frames(rgba, index, cut)

    def _interpolate_frames(self, rgba, index, cut, *, prepared=None):
        frames = []
        if self.interpolation is not None:
            # This legacy total covers evaluation/assembly; first-stage preparation
            # is measured separately and may overlap this lane.
            with self.timings.measure("interpolation"):
                if prepared is None:
                    generated, interpolation_cut = self.interpolation.push_rgba(rgba, index, force_reset=cut)
                else:
                    generated, interpolation_cut = self.interpolation.evaluate_rgba(prepared, index)
            cut = cut or interpolation_cut
            for header, pixels in generated:
                if header["type"] == "repeat":
                    pixels = self.previous if header["source_index"] == index - 1 else rgba
                frames.append(pixels)
            self.previous = rgba
        frames.append(rgba)
        self.output_frames += len(frames)
        return frames, cut

    def prepare_motion_interpolation(self, value, index):
        with self.timings.measure("interpolation_motion_prepare_worker"):
            rgba, cut = value
            return self.interpolation.prepare_motion_rgba(rgba, index, force_reset=cut)

    def estimate_motion_interpolation(self, value, index):
        with self.timings.measure("interpolation_motion_estimate_worker"):
            return self.interpolation.estimate_motion_rgba(value, index)

    def finish_motion_interpolation(self, value, index):
        with self.timings.measure("interpolation_motion_finish_worker"):
            return self.interpolation.finish_motion_rgba(value, index)

    def generate_interpolation(self, value, index):
        with self.timings.measure("interpolation_generate_worker"):
            with self.timings.measure("interpolation"):
                return self.interpolation.generate_rgba(value, index)

    def assemble_interpolation(self, batch, index):
        with self.timings.measure("interpolation_assemble_worker"):
            generated, cut = self.interpolation.assemble_rgba(batch, index)
            rgba = batch.rgba
            frames = []
            for header, pixels in generated:
                if header["type"] == "repeat":
                    pixels = self.previous if header["source_index"] == index - 1 else rgba
                frames.append(pixels)
            self.previous = rgba
            frames.append(rgba)
            self.output_frames += len(frames)
            return frames, cut

    def interpolation_motion_info(self):
        if self.final_motion_info is not None:
            return self.final_motion_info
        if self.interpolation is None:
            return {"interpolation_motion_backend": "disabled"}
        return self.interpolation.motion_info()

    def close_after_neural(self, *, abort=False):
        try:
            if self.interpolation is not None:
                self.final_motion_info = self.interpolation.motion_info()
                self.interpolation.close()
        finally:
            self.interpolation = self.previous = None
            self.stats["output_frames"] = self.output_frames


class IndependentEnhancementSequence(EnhancementSequence):
    """Apply the still-image pipeline under the socket's existing GPU lease."""
    def open_vsr(self):
        self.gpu_uuid = processing_gpu_settings()[0]

    def open_neural(self):
        # Each still operation owns and closes its own VSR and neural sessions.
        pass

    def run_neural(self, value, index):
        if self.controller.cancel.is_set():
            raise Cancelled("Sequence stopped.")
        if index != self.next_index:
            raise ValueError("Input frames must arrive once, in sequence.")
        rgba = value[0]
        current = Image.fromarray(rgba if self.setup["channels"] == 4 else rgba[..., :3])
        try:
            def receive(image, _name):
                nonlocal current
                replacement = image.copy()
                current.close()
                current = replacement

            if current.size != self.target:
                options = ImageUpscaleOptions(ai_gpu_uuid=self.gpu_uuid,
                    vsr_quality=self.setup.get("vsr_quality", 4), size_mode="Custom dimensions",
                    width=self.target[0], height=self.target[1], aspect_lock=False, output_format=NO_SAVE)
                upscale_image(current, options, controller=self.controller, generate_previews=False,
                              on_image=receive, _owns_slot=True)
            if self.setup.get("enable_neural_rendering", True):
                options = ImageConversionOptions(ai_gpu_uuid=self.gpu_uuid, output_format=NO_SAVE,
                    target_width=self.target[0], target_height=self.target[1],
                    iterations=self.setup["independent_iterations"], **self.setup.get("parameters", {}))
                result = convert_images([current], options, controller=self.controller,
                    generate_previews=False, create_zip=False, on_image=receive, _owns_slot=True)
                if not result.successes:
                    raise RuntimeError(result.failures[0].error if result.failures else "Image rendering was cancelled.")
            if self.controller.cancel.is_set():
                raise Cancelled("Sequence stopped.")
            with current.convert("RGBA") as output:
                pixels = np.array(output, dtype=np.uint8)
            self.next_index += 1
            return pixels, False
        finally:
            current.close()

    def run_interpolation(self, value, index):
        rgba, cut = value
        return ([rgba] if self.setup["version"] in (2, 3) else rgba), cut


async def enhancement_socket(websocket: WebSocket):
    await websocket.accept()
    controller = JobController()
    receiver = decoder = packer = vsr_worker = unpacker = neural_worker = flow_worker = interpolation_preparer = interpolator = encoder = sender = processing = stream = executor = cpu_executor = pack_executor = vsr_executor = unpack_executor = flow_executor = neural_executor = interpolation_prepare_executor = interpolation_executor = encode_executor = jpeg_executor = None
    budget = incoming = prepared = packed_queue = vsr_queue = unpacked_queue = flow_queue = neural_queue = interpolation_prepared_queue = interpolation_queue = encoded_queue = None
    queues = []
    pipeline_tasks = []
    extra_executors = []
    queue_totals = _QueueTotals()
    failures = []
    direct = None
    active_credit = None
    complete = False
    timing = _SequenceTimings()
    timing.log("start")
    try:
        setup = validate_setup(await asyncio.wait_for(websocket.receive_json(), IDLE_TIMEOUT))
        input_format = setup.get("input_format", "png")
        upload_chunk_bytes = setup.get("upload_chunk_bytes", CHUNK_BYTES)
        timing.input_format = input_format
        combined = setup["version"] in (2, 3)
        multiplier = setup.get("interpolation_multiplier", 2) if setup.get("enable_frame_interpolation", False) else 1
        output_count = (setup["frame_count"] - 1) * multiplier + 1
        timeout = setup.get("timeout_seconds", 600)
        if setup["version"] == 3:
            # All path checks and the two-way share probe precede queue admission.
            direct = DirectOutput(setup["direct_output"], output_count, setup["channels"], timing)
            await websocket.send_json(dict(type="direct_ready", version=3))
            if await asyncio.wait_for(websocket.receive_json(), min(5, timeout)) != {"type": "direct_confirm"}:
                raise ValueError("Expected direct output confirmation.")
        timing.expected_input, timing.expected_output = setup["frame_count"], output_count
        processing_size = _processing_size(setup)
        reduced = (min(setup["width"], processing_size[0]), min(setup["height"], processing_size[1]))
        timing.log(f"setup v={setup['version']} input={setup['width']}x{setup['height']} "
                   f"output={setup['target_width']}x{setup['target_height']} channels={setup['channels']} input_format={input_format} "
                   f"expected={setup['frame_count']}/{output_count} vsr={reduced != processing_size} "
                   f"vsr_quality={setup.get('vsr_quality', 4)} nr={setup.get('enable_neural_rendering', True)} "
                   f"nr_passes={setup.get('parameters', {}).get('nr_passes', 1)} interp={multiplier} "
                   f"upload_chunk_bytes={upload_chunk_bytes}")
        if setup.get("downscale_after_merserk", False):
            timing.log(f"final_resize_geometry source={setup['width']}x{setup['height']} "
                       f"processing={processing_size[0]}x{processing_size[1]} "
                       f"final={setup['target_width']}x{setup['target_height']} "
                       f"crop={setup.get('downscale_crop', 'disabled')}")
        use_interpolation = combined and setup.get("enable_frame_interpolation", False) and setup["frame_count"] > 1
        use_split_neural = ("independent_iterations" not in setup and setup.get("enable_neural_rendering", True)
                            and DLSSFrameSession is RemoteFrameSession)
        prepare_queue_name = "raw_prepare" if input_format == "raw" else "decode"
        names = ["receive", prepare_queue_name, "pack", "vsr", "unpack", "flow"]
        if use_split_neural:
            names.extend(("neural_prepare", "neural_evaluate"))
        names.append("neural")
        if use_interpolation:
            names.extend(("motion_prepare", "motion_estimate", "motion_finish", "generation"))
        names.append("interpolation")
        if setup.get("downscale_after_merserk", False):
            names.append("final_resize")
        names.append("encode")
        queues = [_MeasuredQueue(name, queue_totals) for name in names]
        by_name = {queue.name: queue for queue in queues}
        incoming, prepared = by_name["receive"], by_name[prepare_queue_name]
        packed_queue, vsr_queue = by_name["pack"], by_name["vsr"]
        unpacked_queue, flow_queue, neural_queue = by_name["unpack"], by_name["flow"], by_name["neural"]
        interpolation_queue, encoded_queue = by_name["interpolation"], by_name["encode"]
        opened = asyncio.Event()
        max_png_bytes = setup["width"] * setup["height"] * 8 + 1024 * 1024
        raw_bytes = setup["width"] * setup["height"] * setup["channels"]
        prepare_workers = 1 if input_format == "raw" else _PNG_DECODE_WORKERS
        budget = _FrameBudget(setup, multiplier)
        timing.log(f"receive_budget frame_limit={budget.frame_limit} per_frame_bytes={budget.per_frame_bytes} "
                   f"history_bytes={budget.history_bytes} estimated_limit_bytes={budget.limit_bytes if budget.limit_bytes is not None else 'natural_no_global_ceiling'} native_scratch=excluded")

        async def receive_frames():
            try:
                for index in range(setup["frame_count"]):
                    header = await asyncio.wait_for(websocket.receive_json(), timeout)
                    if not isinstance(header, dict) or header.get("type") != "frame" or header.get("index") != index:
                        raise ValueError("Expected the next numbered frame.")
                    size = header.get("bytes")
                    if (isinstance(size, bool) or not isinstance(size, int) or
                            (size != raw_bytes if input_format == "raw" else not 0 < size <= max_png_bytes)):
                        raise ValueError(f"Invalid {input_format.upper()} payload length.")
                    # Reserve the entire origin's working-set allowance before reading
                    # payload bytes, avoiding double charges between later stages.
                    await budget.acquire()
                    owned = True
                    try:
                        if controller.cancel.is_set():
                            raise Cancelled("Sequence stopped.")
                        data = bytearray()
                        while len(data) < size:
                            chunk = await asyncio.wait_for(websocket.receive_bytes(), timeout)
                            # The upload cap is negotiated independently from output chunking.
                            if not chunk or len(chunk) > upload_chunk_bytes or len(data) + len(chunk) > size:
                                raise ValueError(f"Invalid {input_format.upper()} chunk length.")
                            data.extend(chunk)
                            timing.input_bytes += len(chunk)
                        timing.received += 1
                        await incoming.put((index, data))
                        owned = False  # The queue now owns the reservation.
                        del data, chunk
                    finally:
                        if owned:
                            budget.release()
                if await asyncio.wait_for(websocket.receive_json(), timeout) != {"type": "end"}:
                    raise ValueError("Expected the end of the frame sequence.")
                await incoming.put(None)
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError):
                    failures.append(exc)
                controller.stop()
                raise

        async def next_item(queue, producer, discard=None, *, drain_ready=False):
            waiting = asyncio.create_task(queue.get())
            delivered = False
            try:
                done, _ = await asyncio.wait((waiting, producer), return_when=asyncio.FIRST_COMPLETED)
                if producer in done and not producer.cancelled() and producer.exception() is not None:
                    # Already encoded output remains valid even if a later origin fails.
                    if not drain_ready or not waiting.done():
                        raise producer.exception()
                item = await waiting
                delivered = True
                return item
            finally:
                if not waiting.done():
                    waiting.cancel()
                elif not delivered and not waiting.cancelled() and waiting.result() is not None:
                    # Failure or cancellation may coincide with taking an item.
                    if discard is None:
                        budget.release()
                    else:
                        discard(waiting.result())

        async def run(function, *args, owner=None):
            return await asyncio.get_running_loop().run_in_executor(owner or executor, function, *args)

        async def stage_frames(source, producer, destination, function, owner, *, wait_open=False):
            """One ordered worker and one whole-origin credit per queue item."""
            owned = False
            work = None
            try:
                if wait_open:
                    await opened.wait()
                while True:
                    item = await next_item(source, producer)
                    if item is None:
                        await destination.put(None)
                        return
                    index, value = item
                    del item
                    owned = True
                    if owner is None:
                        result = function(value, index)
                    else:
                        work = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(owner, function, value, index))
                        result = await asyncio.shield(work)
                        del work
                        work = None
                    del value
                    await destination.put((index, result))
                    owned = False
                    del result
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and not any(exc is prior for prior in failures):
                    failures.append(exc)
                controller.stop()
                # A cancelled future cannot stop the underlying worker.
                if work is not None and not work.done():
                    with anyio.CancelScope(shield=True):
                        with suppress(BaseException):
                            await asyncio.shield(work)
                raise
            finally:
                if owned:
                    budget.release()

        async def resize_frames(source, producer, destination, owner):
            """Resize up to four origins concurrently, handing them off in order."""
            pending = deque()
            incoming_task = None
            ended = False
            peak = 0
            try:
                while pending or not ended:
                    if not ended and len(pending) < _FINAL_RESIZE_WORKERS and incoming_task is None:
                        incoming_task = asyncio.create_task(next_item(source, producer))
                    waiting = ([incoming_task] if incoming_task is not None else [])
                    if pending:
                        waiting.append(pending[0][1])
                    done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                    if incoming_task is not None and incoming_task in done:
                        item = incoming_task.result()
                        incoming_task = None
                        if item is None:
                            ended = True
                        else:
                            index, value = item
                            # Each pending origin retains its credit until ordered handoff.
                            try:
                                future = asyncio.get_running_loop().run_in_executor(owner, stream.final_resize, value, index)
                            except BaseException:
                                budget.release()
                                raise
                            pending.append((index, future))
                            peak = max(peak, len(pending))
                            del item, value
                    if pending and pending[0][1].done():
                        index, future = pending[0]
                        result = future.result()
                        await destination.put((index, result))
                        pending.popleft()
                        del result, future
                await destination.put(None)
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and not any(exc is prior for prior in failures):
                    failures.append(exc)
                controller.stop()
                raise
            finally:
                # Native resize work cannot be cancelled; settle it before releasing credits.
                with anyio.CancelScope(shield=True):
                    if incoming_task is not None:
                        if not incoming_task.done():
                            incoming_task.cancel()
                        with suppress(BaseException):
                            item = await incoming_task
                            if item is not None:
                                budget.release()
                    for _, future in pending:
                        with suppress(BaseException):
                            await asyncio.shield(future)
                        budget.release()
                timing.log(f"final_resize_pool workers={_FINAL_RESIZE_WORKERS} window={_FINAL_RESIZE_WORKERS} peak_jobs={peak}")

        async def decode_frames():
            """Decode origins concurrently and hand them off in order."""
            pending = deque()
            incoming_task = None
            ended = False
            peak = 0
            try:
                while pending or not ended:
                    if not ended and len(pending) < prepare_workers and incoming_task is None:
                        async def receive_one():
                            started = time.perf_counter()
                            item = await next_item(incoming, receiver)
                            if item is not None:
                                timing.record("input_wait", time.perf_counter() - started)
                            return item
                        incoming_task = asyncio.create_task(receive_one())
                    waiting = ([incoming_task] if incoming_task is not None else [])
                    if pending:
                        waiting.append(pending[0][1])
                    done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                    if incoming_task is not None and incoming_task in done:
                        item = incoming_task.result()
                        incoming_task = None
                        if item is None:
                            ended = True
                        else:
                            index, value = item
                            # The pending entry owns this origin until its ordered handoff.
                            try:
                                prepare = stream.raw_prepare if input_format == "raw" else stream.decode_prepare
                                future = asyncio.get_running_loop().run_in_executor(cpu_executor, prepare, value)
                            except BaseException:
                                budget.release()
                                raise
                            pending.append((index, future))
                            peak = max(peak, len(pending))
                            del item, value
                    if pending and pending[0][1].done():
                        index, future = pending[0]
                        result = future.result()
                        await prepared.put((index, result))
                        pending.popleft()
                        del result, future
                await prepared.put(None)
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and not any(exc is prior for prior in failures):
                    failures.append(exc)
                controller.stop()
                raise
            finally:
                # Futures keep their inputs alive; settle them before releasing credits.
                with anyio.CancelScope(shield=True):
                    if incoming_task is not None:
                        if not incoming_task.done():
                            incoming_task.cancel()
                        try:
                            item = await incoming_task
                            if item is not None:
                                budget.release()
                        except BaseException:
                            pass
                    for _, future in pending:
                        with suppress(BaseException):
                            await asyncio.shield(future)
                        budget.release()
                timing.log(f"{'raw_prepare' if input_format == 'raw' else 'png_decode'}_pool "
                           f"workers={prepare_workers} window={prepare_workers} peak_jobs={peak}")

        async def encode_frames():
            """Emit each encoded frame as soon as it is ready, keeping one origin credit."""
            lease = None
            transferred = False
            work = None
            written_index = 0
            try:
                while True:
                    item = await next_item(interpolation_queue, interpolator, drain_ready=True)
                    if item is None:
                        await encoded_queue.put(None)
                        return
                    index, value = item
                    del item
                    lease = _OriginCredit(budget)
                    transferred = False
                    if combined:
                        frames, cut = value
                        frames = deque(frames)
                        del value
                        first = True
                        while frames:
                            frame = frames.popleft()
                            if direct is not None:
                                work = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(encode_executor, direct.write, written_index, frame))
                            else:
                                work = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(encode_executor, stream.encode, frame))
                            output = await asyncio.shield(work)
                            written_index += 1
                            del work, frame
                            work = None
                            last = not frames
                            await encoded_queue.put((index, output, cut, first, last, lease))
                            if last:
                                transferred = True
                            del output
                            first = False
                        del frames
                    else:
                        work = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(encode_executor, stream.push_neural, value, index))
                        output, cut = await asyncio.shield(work)
                        del work, value
                        work = None
                        await encoded_queue.put((index, output, cut, True, True, lease))
                        transferred = True
                        del output
                    lease = None
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and not any(exc is prior for prior in failures):
                    failures.append(exc)
                controller.stop()
                if work is not None and not work.done():
                    with anyio.CancelScope(shield=True):
                        with suppress(BaseException):
                            await asyncio.shield(work)
                raise
            finally:
                if lease is not None and not transferred:
                    lease.release()

        async def encode_jpeg_frames():
            """Prepare concurrently, write as ready, and publish in index order.

            The window includes written-but-not-published metadata so a stalled
            early frame cannot cause an unbounded reorder buffer.
            """
            pending = {}
            ready = {}
            leases = set()
            source = None
            work = None
            frames = deque()
            next_output = next_publish = 0
            ended = False
            peak = 0
            pool_started = time.perf_counter()
            try:
                while True:
                    while frames and len(pending) + len(ready) < _DIRECT_JPEG_WINDOW:
                        index, frame, cut, first, last, lease = frames.popleft()
                        started = time.perf_counter()
                        future = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(
                            jpeg_executor, direct.prepare_jpeg, next_output, frame))
                        pending[future] = (next_output, index, cut, first, last, lease, started)
                        next_output += 1
                        peak = max(peak, len(pending) + len(ready))
                        del frame
                    while next_publish in ready:
                        index, cut, first, last, lease = ready.pop(next_publish)
                        await encoded_queue.put((index, None, cut, first, last, lease))
                        if last:
                            leases.discard(lease)
                        next_publish += 1
                    if frames and len(pending) + len(ready) < _DIRECT_JPEG_WINDOW:
                        continue
                    if ended and not frames and not pending and not ready:
                        await encoded_queue.put(None)
                        return
                    if not ended and not frames and source is None and len(pending) + len(ready) < _DIRECT_JPEG_WINDOW:
                        source = asyncio.create_task(next_item(interpolation_queue, interpolator, drain_ready=True))
                    waiting = set(pending)
                    if source is not None:
                        waiting.add(source)
                    done, not_done = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                    # One disk owner commits whichever prepared frame finishes first.
                    for future in done & pending.keys():
                        output_index, index, cut, first, last, lease, started = pending.pop(future)
                        files = future.result()
                        work = asyncio.ensure_future(asyncio.get_running_loop().run_in_executor(
                            encode_executor, direct.write_prepared, files))
                        await asyncio.shield(work)
                        work = None
                        timing.record("direct_job_dispatch_to_write", time.perf_counter() - started)
                        ready[output_index] = (index, cut, first, last, lease)
                        del files
                    if source is not None and source in done:
                        item = source.result()
                        source = None
                        if item is None:
                            ended = True
                        else:
                            index, value = item
                            output_frames, cut = value
                            lease = _OriginCredit(budget)
                            leases.add(lease)
                            count = len(output_frames)
                            frames.extend((index, frame, cut, i == 0, i == count - 1, lease)
                                          for i, frame in enumerate(output_frames))
                            del item, value, output_frames
                    # Futures retain their result bytes; drop this batch before admitting more jobs.
                    future = None
                    del done, waiting, not_done
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and not any(exc is prior for prior in failures):
                    failures.append(exc)
                controller.stop()
                raise
            finally:
                # Executor cancellation cannot stop active I/O or compression.
                with anyio.CancelScope(shield=True):
                    if source is not None:
                        if not source.done():
                            source.cancel()
                        with suppress(BaseException):
                            item = await source
                            if item is not None:
                                budget.release()
                    if work is not None:
                        with suppress(BaseException):
                            await asyncio.shield(work)
                    for future in pending:
                        with suppress(BaseException):
                            await asyncio.shield(future)
                    for lease in leases:
                        lease.release()
                timing.log(f"direct_jpeg_pool workers={_DIRECT_JPEG_WORKERS} window={_DIRECT_JPEG_WINDOW} "
                           f"peak_jobs={peak} wall_s={time.perf_counter()-pool_started:.3f}")

        def wire_stabilization(first=True):
            info = {}
            if first and setup.get("gpu_stabilization", False) and hasattr(stream, "stabilization_info"):
                info.update(stream.stabilization_info())
            if first and setup.get("gpu_interpolation_motion", False):
                info.update(stream.interpolation_motion_info() if hasattr(stream, "interpolation_motion_info")
                            else {"interpolation_motion_backend": "disabled"})
            return info

        async def send_frames():
            """Send completed frames in order and release each origin after its last frame."""
            nonlocal active_credit
            output_index = 0
            try:
                while True:
                    item = await next_item(encoded_queue, encoder, discard=lambda value: value[5].release(), drain_ready=True)
                    if item is None:
                        break
                    actual_index, output, cut, first, last, active_credit = item
                    del item
                    if first:
                        timing.processed += 1
                    if direct is None:
                        with timing.measure("output_send"):
                            metadata = wire_stabilization(output_index == 0)
                            await asyncio.wait_for(websocket.send_json(dict(type="enhanced", index=output_index,
                                bytes=len(output), scene_cut=cut, **metadata)), timeout)
                            for offset in range(0, len(output), CHUNK_BYTES):
                                chunk = output[offset:offset + CHUNK_BYTES]
                                await asyncio.wait_for(websocket.send_bytes(chunk), timeout)
                                timing.output_bytes += len(chunk)
                        del chunk
                    output_index += 1
                    timing.sent += 1
                    if timing.first_output is None:
                        timing.first_output = round(time.perf_counter() - timing.started, 3)
                    del output
                    if last:
                        if direct is not None or combined:
                            acknowledgment = dict(type="frame_done", index=actual_index,
                                                  **wire_stabilization(actual_index == 0))
                            if direct is not None:
                                acknowledgment["written"] = output_index
                                with timing.measure("output_send"):
                                    await asyncio.wait_for(websocket.send_json(acknowledgment), timeout)
                            else:
                                await asyncio.wait_for(websocket.send_json(acknowledgment), timeout)
                        active_credit.release()
                    active_credit = None
                if output_index != output_count:
                    raise RuntimeError("Interpolation returned an incomplete output sequence.")
            except BaseException as exc:
                if not isinstance(exc, asyncio.CancelledError) and not any(exc is prior for prior in failures):
                    failures.append(exc)
                controller.stop()
                raise

        timing.queue_started = time.perf_counter()
        async with queued_socket_job(websocket, controller, setup):
            elapsed = time.perf_counter() - timing.queue_started
            timing.stages["queue"] = (1, elapsed, elapsed)
            timing.queue_finished = True
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal")
            cpu_executor = ThreadPoolExecutor(max_workers=prepare_workers,
                thread_name_prefix="vts-temporal-raw-prepare" if input_format == "raw" else "vts-temporal-decode")
            encode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-encode")
            if direct is not None and direct.format == "jpg":
                jpeg_executor = ThreadPoolExecutor(max_workers=_DIRECT_JPEG_WORKERS, thread_name_prefix="vts-jpeg-prepare")
            use_vsr = reduced != processing_size
            if use_vsr or setup.get("enable_neural_rendering", True):
                pack_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-pack")
            if use_vsr:
                vsr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-vsr")
                unpack_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-unpack")
            if setup.get("enable_neural_rendering", True):
                neural_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-neural")
                flow_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-flow")
            if use_interpolation:
                interpolation_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-interpolation")
                interpolation_prepare_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-temporal-interpolation-guide")
            stream_type = (IndependentEnhancementSequence if "independent_iterations" in setup else
                           CombinedEnhancementSequence if combined else EnhancementSequence)
            stream = stream_type(setup, controller)
            stream.timings = timing
            stream._socket_pipeline = True
            try:
                with timing.measure("open"):
                    processing = asyncio.create_task(run(stream.open_vsr, owner=vsr_executor))
                    await asyncio.shield(processing)
                    processing = asyncio.create_task(run(stream.open_neural, owner=neural_executor))
                    await asyncio.shield(processing)
                    processing = asyncio.create_task(run(stream.open_after_neural, owner=interpolation_executor))
                    await asyncio.shield(processing)
                opened.set()
                receiver = asyncio.create_task(receive_frames())
                decoder = asyncio.create_task(decode_frames())
                packer = asyncio.create_task(stage_frames(prepared, decoder, packed_queue,
                    stream.pack_prepared, pack_executor, wait_open=True))
                vsr_worker = asyncio.create_task(stage_frames(packed_queue, packer, vsr_queue,
                    stream.run_vsr, vsr_executor, wait_open=True))
                unpacker = asyncio.create_task(stage_frames(vsr_queue, vsr_worker, unpacked_queue,
                    stream.unpack_vsr, unpack_executor))
                flow_worker = asyncio.create_task(stage_frames(unpacked_queue, unpacker, flow_queue,
                    getattr(stream, "prepare_flow", lambda value, index: value), flow_executor, wait_open=True))
                pipeline_tasks.extend((receiver, decoder, packer, vsr_worker, unpacker, flow_worker))
                if getattr(stream, "_split_neural", False):
                    neural_prep_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-neural-prepare")
                    neural_finish_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-neural-finish")
                    extra_executors.extend((neural_prep_executor, neural_finish_executor))
                    neural_prep = asyncio.create_task(stage_frames(flow_queue, flow_worker, by_name["neural_prepare"],
                        stream.prepare_neural_split, neural_prep_executor))
                    neural_eval = asyncio.create_task(stage_frames(by_name["neural_prepare"], neural_prep, by_name["neural_evaluate"],
                        stream.evaluate_neural_split, neural_executor))
                    neural_worker = asyncio.create_task(stage_frames(by_name["neural_evaluate"], neural_eval, neural_queue,
                        stream.finish_neural_split, neural_finish_executor))
                    pipeline_tasks.extend((neural_prep, neural_eval, neural_worker))
                else:
                    neural_worker = asyncio.create_task(stage_frames(flow_queue, flow_worker, neural_queue,
                        stream.run_neural, neural_executor))
                    pipeline_tasks.append(neural_worker)
                if use_interpolation:
                    motion_estimate_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-motion-estimate")
                    motion_finish_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-motion-finish")
                    assembly_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vts-interpolation-assembly")
                    extra_executors.extend((motion_estimate_executor, motion_finish_executor, assembly_executor))
                    motion_prepare = asyncio.create_task(stage_frames(neural_queue, neural_worker, by_name["motion_prepare"],
                        stream.prepare_motion_interpolation, interpolation_prepare_executor))
                    motion_estimate = asyncio.create_task(stage_frames(by_name["motion_prepare"], motion_prepare, by_name["motion_estimate"],
                        stream.estimate_motion_interpolation, motion_estimate_executor))
                    motion_finish = asyncio.create_task(stage_frames(by_name["motion_estimate"], motion_estimate, by_name["motion_finish"],
                        stream.finish_motion_interpolation, motion_finish_executor))
                    generation = asyncio.create_task(stage_frames(by_name["motion_finish"], motion_finish, by_name["generation"],
                        stream.generate_interpolation, interpolation_executor))
                    interpolator = asyncio.create_task(stage_frames(by_name["generation"], generation, interpolation_queue,
                        stream.assemble_interpolation, assembly_executor))
                    pipeline_tasks.extend((motion_prepare, motion_estimate, motion_finish, generation, interpolator))
                else:
                    interpolator = asyncio.create_task(stage_frames(neural_queue, neural_worker, interpolation_queue,
                        stream.run_interpolation, interpolation_executor))
                    pipeline_tasks.append(interpolator)
                if setup.get("downscale_after_merserk", False):
                    resize_executor = ThreadPoolExecutor(max_workers=_FINAL_RESIZE_WORKERS, thread_name_prefix="vts-final-resize")
                    extra_executors.append(resize_executor)
                    resizer = asyncio.create_task(resize_frames(interpolation_queue, interpolator, by_name["final_resize"],
                        resize_executor))
                    pipeline_tasks.append(resizer)
                    interpolation_queue, interpolator = by_name["final_resize"], resizer
                encoder = asyncio.create_task(encode_jpeg_frames() if jpeg_executor is not None else encode_frames())
                pipeline_tasks.append(encoder)
                ready = dict(type="ready", version=setup["version"], chunk_bytes=CHUNK_BYTES,
                    output_count=output_count, width=setup["target_width"], height=setup["target_height"],
                    channels=setup["channels"])
                if "independent_iterations" in setup:
                    ready["independent_iterations"] = setup["independent_iterations"]
                if "upload_chunk_bytes" in setup:
                    ready["upload_chunk_bytes"] = upload_chunk_bytes
                if "input_format" in setup:
                    ready["input_format"] = input_format
                if setup.get("downscale_after_merserk", False):
                    ready["downscale_after_merserk"] = True
                if "frame_limit" in setup:
                    ready["frame_limit"] = setup["frame_limit"]
                ready.update(wire_stabilization())
                if direct is not None:
                    ready["direct_output"] = True
                await websocket.send_json(ready)
                sender = asyncio.create_task(send_frames())
                pipeline_tasks.append(sender)
                await asyncio.shield(sender)
                complete = True
            finally:
                # Keep the GPU slot until outstanding work and native cleanup finish.
                with anyio.CancelScope(shield=True):
                    # Stop the whole pipeline before closing native owners; each
                    # stage retains its origin credit until its worker settles.
                    tasks = pipeline_tasks
                    for task in tasks:
                        if task is not None and not task.done():
                            task.cancel()
                    if not complete:
                        controller.stop()
                    for task in tasks:
                        if task is not None:
                            with suppress(BaseException):
                                await task
                    if processing is not None and not processing.done():
                        with suppress(Exception):
                            await asyncio.shield(processing)
                    try:
                        with timing.measure("cleanup"):
                            try:
                                await run(lambda: stream.close_after_neural(abort=not complete or controller.cancel.is_set()), owner=interpolation_executor)
                            finally:
                                try:
                                    await run(lambda: stream.close_neural(abort=not complete or controller.cancel.is_set()), owner=neural_executor)
                                finally:
                                    await run(lambda: stream.close_vsr(abort=not complete or controller.cancel.is_set()), owner=vsr_executor)
                    finally:
                        if active_credit is not None:
                            active_credit.release()
                            active_credit = None
                        for queue in queues[:-1]:
                            while not queue.empty():
                                item = queue.get_nowait()
                                if item is not None:
                                    budget.release()
                        while not encoded_queue.empty():
                            item = encoded_queue.get_nowait()
                            if item is not None:
                                item[5].release()
        done = dict(type="done", stats=stream.stats)
        done.update(wire_stabilization())
        if direct is not None:
            done["direct_output"] = dict(count=output_count, width=setup["target_width"], height=setup["target_height"],
                                         channels=3 if direct.format == "jpg" else setup["channels"])
        await websocket.send_json(done)
        timing.status = "complete"
    except (WebSocketDisconnect, asyncio.CancelledError):
        timing.status = "cancelled"
        controller.stop()
    except Exception as exc:
        if failures and isinstance(exc, Cancelled):
            exc = failures[0]
        with suppress(Exception):
            await websocket.send_json(dict(type="error", message=str(exc),
                code=RECOVERY_CODE if isinstance(exc, WorkerLost) else None))
    finally:
        if receiver is not None:
            receiver.cancel()
            with suppress(BaseException):
                await receiver
        for owner in (*extra_executors, jpeg_executor, encode_executor, interpolation_executor, interpolation_prepare_executor, neural_executor, flow_executor, unpack_executor,
                      vsr_executor, pack_executor, cpu_executor, executor):
            if owner is not None:
                owner.shutdown(wait=True, cancel_futures=True)
        if direct is not None:
            timing.log(f"direct_output file_bytes={direct.bytes_written} success={timing.status == 'complete'}")
            direct.close(success=timing.status == "complete")
        with suppress(Exception):
            await websocket.close()
        if timing.queue_started is not None and not timing.queue_finished:
            elapsed = time.perf_counter() - timing.queue_started
            timing.stages["queue"] = (1, elapsed, elapsed)
        if budget is not None:
            timing.log(f"receive_peak frames={budget.peak_frames} frame_limit={budget.frame_limit} "
                       f"estimated_bytes={budget.peak_bytes} remaining={budget.frames}")
        if queues:
            timing.log(f"queue_peak items={queue_totals.peak_items} logical_bytes={queue_totals.peak_bytes} "
                       f"remaining_items={queue_totals.items} remaining_bytes={queue_totals.bytes}")
            for queue in queues:
                timing.log(f"queue={queue.name} peak_items={queue.peak_items} peak_logical_bytes={queue.peak_bytes} "
                           f"put_wait_s={queue.put_wait:.3f}/{queue.put_count} get_wait_s={queue.get_wait:.3f}/{queue.get_count}")
        timing.summary()
