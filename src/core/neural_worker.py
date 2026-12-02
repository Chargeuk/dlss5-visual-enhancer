"""Restartable host-frame neural worker. Only trusted anonymous pipes use pickle."""
from __future__ import annotations

import atexit
import contextlib
import logging
import os
import pickle
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

from .jobs import Cancelled
from .neural_bridge import NeuralBridgeError, NeuralBridgePoisonedError
from .worker_job import own_process

RECOVERY_CODE = "NEURAL_WORKER_RESTARTED"


class WorkerLost(NeuralBridgeError):
    """The worker was discarded; temporal callers must replay their inputs."""


def send(pipe, value):
    payload = pickle.dumps(value, protocol=5)
    pipe.write(struct.pack('<Q', len(payload)))
    pipe.write(payload)
    pipe.flush()


def receive(pipe):
    def exact(size):
        data = bytearray()
        while len(data) < size:
            block = pipe.read(size - len(data))
            if not block:
                raise EOFError('Neural worker exited')
            data.extend(block)
        return data
    length, = struct.unpack('<Q', exact(8))
    if length > 32 * 1024 * 1024:
        raise ValueError('Invalid worker control payload')
    return pickle.loads(exact(length))


class Worker:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.responses = None
        self.generation = 0
        self.close_job = None
        self.scratch = None

    def stop(self):
        with self.lock:
            process, self.process = self.process, None
            if process is None:
                if self.scratch is not None:
                    self.scratch.cleanup(); self.scratch = None
                return
            if self.close_job is not None:
                self.close_job(); self.close_job = None
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            for stream in (process.stdin, process.stdout):
                with contextlib.suppress(Exception): stream.close()
            if self.scratch is not None:
                self.scratch.cleanup(); self.scratch = None

    def cleanup(self):
        """Clean an existing child without creating one for a non-neural job."""
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                return
            from .jobs import JobController
            try:
                self.call(dict(op='cleanup'), JobController(), timeout=30)
            except Exception:
                # Completed results are already outside the worker. A failed
                # cleanup discards it without turning success into render failure.
                logging.getLogger(__name__).exception('Neural worker cleanup failed')
                self.stop()

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.stop()
        root = Path(__file__).resolve().parents[2]
        (root/'temp').mkdir(exist_ok=True)
        # NVIDIA can retain extracted DLL cache files after the child exits.
        # Best-effort cache cleanup must never prevent replacing a dead worker.
        self.scratch = tempfile.TemporaryDirectory(prefix='neural-worker-',dir=root/'temp',ignore_cleanup_errors=True)
        env = dict(os.environ, MERSERK_NEURAL_WORKER='1', PYTHONIOENCODING='utf-8',
                   TEMP=self.scratch.name,TMP=self.scratch.name)
        process = subprocess.Popen([sys.executable, str(root/'tools'/'neural_worker.py')],
            cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.process = process
        try: self.close_job = own_process(process)
        except BaseException:
            self.stop()
            raise
        self.generation += 1
        responses = self.responses = queue.Queue()
        def reader():
            try:
                while True: responses.put(receive(process.stdout))
            except (EOFError, OSError, ValueError) as exc:
                responses.put(exc)
        threading.Thread(target=reader, daemon=True, name='neural-worker-replies').start()

    @contextlib.contextmanager
    def _cancellable_lock(self, controller):
        while not self.lock.acquire(timeout=.1):
            if controller.cancel.is_set():
                raise Cancelled('Render cancelled.')
        try:
            if controller.cancel.is_set():
                raise Cancelled('Render cancelled.')
            yield
        finally:
            self.lock.release()

    def call(self, command, controller, timeout=200, progress=None, timing_sink=None):
        with self._cancellable_lock(controller):
            if controller.cancel.is_set():
                raise Cancelled('Render cancelled.')
            self.start()
            try:
                if timing_sink is None:
                    send(self.process.stdin, command)
                else:
                    write_started = time.perf_counter()
                    send(self.process.stdin, command)
                    timing_sink['command_write_seconds'] = time.perf_counter() - write_started
                    reply_started = time.perf_counter()
                deadline = time.monotonic() + timeout
                while True:
                    if controller.cancel.is_set():
                        self.stop()
                        raise Cancelled('Render cancelled; its neural worker was stopped.')
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Neural worker did not respond before its deadline')
                    try: response = self.responses.get(timeout=.1)
                    except queue.Empty: continue
                    if isinstance(response, Exception): raise response
                    if 'progress' in response:
                        deadline = time.monotonic() + timeout
                        if progress: progress(*response['progress'])
                        continue
                    if response.get('fatal'):
                        raise WorkerLost(response['error'])
                    if 'error' in response:
                        raise NeuralBridgeError(response['error'])
                    if timing_sink is not None:
                        timing_sink['reply_wait_seconds'] = time.perf_counter() - reply_started
                    return response
            except (EOFError, OSError, TimeoutError, WorkerLost) as exc:
                logging.getLogger(__name__).warning('Discarding neural worker after failure: %s', exc)
                self.stop()
                raise WorkerLost(f'{RECOVERY_CODE}: {exc}') from exc
            except BaseException:
                self.stop()
                raise


WORKER = Worker()
atexit.register(WORKER.stop)


@dataclass(eq=False)
class FrameTicket:
    slot: int
    index: int
    reset: bool
    pts: int
    has_motion: bool
    state: str = 'preparing'
    packed: bool = False


class RemoteFrameSession:
    """Keep Python/web state alive while the native DLL lives in a child process."""
    def __init__(self, **kwargs):
        if kwargs.get('cuda_video'):
            raise ValueError('CUDA video sessions must be created inside the neural worker.')
        self.controller = kwargs.pop('controller')
        self.pipelined_frames = kwargs.pop('pipelined_frames', False)
        self.recover_reset_frames = kwargs.pop('recover_reset_frames', True)
        self.expected = kwargs.get('frame_count')
        self.sent = 0
        self.next_index = None
        self.retries = 0
        self.closed = False
        self.completed_frames = None
        self.kwargs = kwargs
        self.token = uuid.uuid4().hex
        self.native_settings = dict(kwargs['native_settings'])
        self.composition_mask = kwargs.get('composition_mask')
        self.runtime_bundle = kwargs['runtime_bundle']
        self.factor, self.mode = kwargs['factor'], kwargs['mode']
        self.output_width = self.render_width = kwargs['output_width']
        self.output_height = self.render_height = kwargs['output_height']
        self.minimum_width = self.minimum_height = 64
        self.maximum_width = self.maximum_height = 16384
        self.setup_result = 1
        self._status = {}
        self._logs = []
        self._prior_frames = self._prior_evaluations = self._prior_resets = 0
        self._external_host_flow = bool(kwargs.get('external_host_flow', False))
        pixels = self.output_width*self.output_height
        self._slot_condition = threading.Condition()
        self._slots = []
        self._tickets = [None] * 3
        self._pipeline_error = None
        self._prepare_next = None
        self._evaluate_next = None
        self._local_timings = dict(input_conversion_seconds=0.0, output_conversion_seconds=0.0,
                                   ipc_seconds=0.0, native_wall_seconds=0.0, slot_wait_seconds=0.0,
                                   command_write_seconds=0.0, reply_wait_seconds=0.0)
        if self.pipelined_frames:
            # Each stage owns its slot until output conversion completes.
            self.slot_stride = (pixels * (33 if self._external_host_flow else 25) + 3) & ~3
            self.memory = SharedMemory(create=True, size=self.slot_stride * 3)
            for slot in range(3):
                base = slot * self.slot_stride
                shape = (self.output_height, self.output_width)
                source = np.ndarray((*shape, 3), np.float32, buffer=self.memory.buf, offset=base)
                destination = np.ndarray((*shape, 3), np.float32, buffer=self.memory.buf, offset=base + pixels * 12)
                motion = (np.ndarray((*shape, 2), np.float32, buffer=self.memory.buf, offset=base + pixels * 24)
                          if self._external_host_flow else None)
                alpha = np.ndarray(shape, np.uint8, buffer=self.memory.buf,
                                   offset=base + pixels * (32 if motion is not None else 24))
                self._slots.append((source, destination, alpha, motion))
            self.input = self.output = self.motion = None
        else:
            self.memory = SharedMemory(create=True, size=pixels*(16 if self._external_host_flow else 8))
            self.input = np.ndarray((self.output_height,self.output_width,4), np.uint8, buffer=self.memory.buf)
            self.output = np.ndarray(self.input.shape, np.uint8, buffer=self.memory.buf, offset=self.input.nbytes)
            self.motion = (np.ndarray((self.output_height,self.output_width,2), np.float32,
                                      buffer=self.memory.buf, offset=pixels*8)
                           if self._external_host_flow else None)
        try:
            try: self._open()
            except WorkerLost:
                if not self.recover_reset_frames: raise
                self.retries += 1
                self._open()
        except BaseException:
            self._release_memory()
            raise

    def _open(self):
        kwargs = dict(self.kwargs, frame_count=None)
        self._update(WORKER.call(dict(op='open',token=self.token,kwargs=kwargs,memory=self.memory.name, pipelined_frames=self.pipelined_frames), self.controller))
        self.generation = WORKER.generation

    def _update(self, response):
        self.diagnostics = response['diagnostics']
        self.diagnostics.frames += self._prior_frames
        self.diagnostics.feature_evaluations += self._prior_evaluations
        self.diagnostics.scene_resets += self._prior_resets
        self.process_timings = dict(response['timings'])
        if self.pipelined_frames:
            for key, value in self._local_timings.items():
                self.process_timings[key] = self.process_timings.get(key, 0.0) + value
        self.bridge_status = response['status']
        self._status = dict(self.bridge_status)
        self._logs = response['logs']

    @property
    def bridge_logs(self): return list(self._logs)
    @property
    def logs(self): return self.bridge_logs
    @property
    def bridge_log_dropped_lines(self): return 0

    def structured_status(self):
        return dict(self._status, **self.diagnostics.as_dict(), worker_restarts=self.retries,
                    worker_pid=WORKER.process.pid if WORKER.process is not None else None)

    def process(self, *, index, rgba, reset, pts, motion=None, output_buffer=None):
        if self.pipelined_frames: raise RuntimeError('Use the pipelined frame API for this session.')
        if self.closed: raise RuntimeError('Neural session is closed.')
        if rgba.dtype != np.uint8 or rgba.shape != self.input.shape:
            raise ValueError('Neural input must be RGBA8 at the negotiated dimensions.')
        if self.next_index is not None and index != self.next_index:
            raise ValueError('Neural frames must have consecutive indices.')
        if output_buffer is not None and (output_buffer.shape != rgba.shape or output_buffer.dtype != np.uint8):
            raise ValueError('Invalid neural output buffer.')
        np.copyto(self.input, rgba)
        if motion is not None:
            if self.motion is None or motion.dtype != np.float32 or motion.shape != self.motion.shape:
                raise ValueError('Invalid shared host stabilization flow.')
            np.copyto(self.motion, motion)
        command = dict(has_motion=motion is not None, op='process',token=self.token,index=index,reset=reset,pts=pts,
                       settings=self.native_settings)
        try:
            if WORKER.generation != self.generation or WORKER.process is None or WORKER.process.poll() is not None:
                WORKER.stop()
                raise WorkerLost(RECOVERY_CODE)
            response = WORKER.call(command,self.controller)
        except WorkerLost:
            # Only reset frames are independently reproducible. A temporal stream
            # must replay from its original inputs to rebuild both VSR/NR history.
            if not self.recover_reset_frames or not reset or self.retries:
                raise
            self.retries += 1
            self._prior_frames = self.diagnostics.frames
            self._prior_evaluations = self.diagnostics.feature_evaluations
            self._prior_resets = self.diagnostics.scene_resets
            self._open()
            response = WORKER.call(command,self.controller)
        self._update(response)
        self.sent += 1
        self.next_index = index+1
        result = self.output.copy() if output_buffer is None else output_buffer
        if output_buffer is not None: np.copyto(result,self.output)
        return result, pts

    def _check_pipeline(self):
        if not self.pipelined_frames:
            raise RuntimeError('Pipelined frames are not enabled.')
        if self.controller.cancel.is_set():
            raise Cancelled('Render cancelled.')
        if self.closed:
            raise RuntimeError('Neural session is closed.')
        if self._pipeline_error is not None:
            raise WorkerLost('Neural pipeline was discarded after a frame failed.') from self._pipeline_error

    def _poison_pipeline(self, exc):
        with self._slot_condition:
            self._pipeline_error = exc
            self._slot_condition.notify_all()

    def prepare_frame(self, *, index, rgba, reset, pts, motion=None):
        self._check_pipeline()
        shape = (self.output_height, self.output_width)
        if rgba.dtype != np.uint8 or rgba.shape != (*shape, 4):
            raise ValueError('Neural input must be RGBA8 at the negotiated dimensions.')
        if motion is not None and (not self._external_host_flow or motion.dtype != np.float32 or motion.shape != (*shape, 2)):
            raise ValueError('Invalid shared host stabilization flow.')
        slot_wait_started = time.perf_counter()
        with self._slot_condition:
            while True:
                self._check_pipeline()
                if self._prepare_next is not None and index != self._prepare_next:
                    raise ValueError('Neural frames must have consecutive indices.')
                slot = next((i for i, ticket in enumerate(self._tickets) if ticket is None), None)
                if slot is not None:
                    ticket = FrameTicket(slot, index, bool(reset), pts, motion is not None)
                    self._tickets[slot] = ticket
                    self._local_timings['slot_wait_seconds'] += time.perf_counter() - slot_wait_started
                    self._prepare_next = index + 1
                    break
                self._slot_condition.wait(.1)
        try:
            started = time.perf_counter()
            source, _, alpha, flow = self._slots[slot]
            np.multiply(rgba[..., :3], 1.0 / 255.0, out=source, casting='unsafe')
            np.copyto(alpha, rgba[..., 3])
            if motion is not None: np.copyto(flow, motion)
            elapsed = time.perf_counter() - started
            with self._slot_condition:
                self._local_timings['input_conversion_seconds'] += elapsed
                ticket.state = 'prepared'
            return ticket
        except BaseException as exc:
            self._poison_pipeline(exc)
            raise

    def evaluate_frame(self, ticket):
        with self._slot_condition:
            self._check_pipeline()
            if not isinstance(ticket, FrameTicket) or not 0 <= ticket.slot < 3 or self._tickets[ticket.slot] is not ticket or ticket.state != 'prepared':
                raise ValueError('Invalid or already evaluated frame ticket.')
            if self._evaluate_next is not None and ticket.index != self._evaluate_next:
                raise ValueError('Neural frames must be evaluated in order.')
            ticket.state = 'evaluating'
        command = dict(op='evaluate_float', token=self.token, slot=ticket.slot, index=ticket.index,
                       reset=ticket.reset, pts=ticket.pts, has_motion=ticket.has_motion,
                       settings=self.native_settings)
        try:
            if WORKER.generation != self.generation or WORKER.process is None or WORKER.process.poll() is not None:
                raise WorkerLost(RECOVERY_CODE)
            started = time.perf_counter()
            command_timings = {}
            response = WORKER.call(command, self.controller, timing_sink=command_timings)
            elapsed = time.perf_counter() - started
            with self._slot_condition:
                for key in ('command_write_seconds', 'reply_wait_seconds'):
                    self._local_timings[key] += command_timings.get(key, 0.0)
                self._local_timings['ipc_seconds'] += elapsed
                self._local_timings['native_wall_seconds'] += response.get('native_wall_seconds', 0.0)
                self._update(response)
                self.sent += 1
                self.next_index = self._evaluate_next = ticket.index + 1
                ticket.packed = bool(response.get('packed', False))
                ticket.state = 'evaluated'
            return ticket
        except BaseException as exc:
            self._poison_pipeline(exc)
            raise

    def finish_frame(self, ticket):
        with self._slot_condition:
            self._check_pipeline()
            if not isinstance(ticket, FrameTicket) or not 0 <= ticket.slot < 3 or self._tickets[ticket.slot] is not ticket or ticket.state != 'evaluated':
                raise ValueError('Invalid or unfinished frame ticket.')
            ticket.state = 'finishing'
        try:
            started = time.perf_counter()
            _, destination, alpha, _ = self._slots[ticket.slot]
            result = np.empty((self.output_height, self.output_width, 4), np.uint8)
            if ticket.packed:
                packed = destination.view(np.uint8).reshape(-1)[:result.size].reshape(result.shape)
                np.copyto(result, packed)
            else:
                np.clip(destination, 0.0, 1.0, out=destination)
                np.multiply(destination, 255.0, out=destination)
                np.copyto(result[..., :3], destination, casting='unsafe')
            result[..., 3] = alpha
            elapsed = time.perf_counter() - started
            with self._slot_condition:
                self._local_timings['output_conversion_seconds'] += elapsed
                self.process_timings['output_conversion_seconds'] = self._local_timings['output_conversion_seconds']
                ticket.state = 'finished'
                self._tickets[ticket.slot] = None
                self._slot_condition.notify_all()
            return result, ticket.pts
        except BaseException as exc:
            self._poison_pipeline(exc)
            raise

    def update_composition_mask(self, selection, feather):
        self._update(WORKER.call(dict(op='mask',token=self.token,selection=selection,feather=feather),self.controller))
        self.composition_mask = selection
        self.kwargs['composition_mask'] = selection
        self.kwargs['native_settings']['mask_feather'] = feather

    def _release_memory(self):
        self.input = self.output = self.motion = None
        self._slots.clear()
        self.memory.close()
        self.memory.unlink()

    def _finish(self, abort):
        if self.closed: return
        try:
            if WORKER.process is not None and WORKER.process.poll() is None and WORKER.generation == self.generation:
                if self.controller.cancel.is_set():
                    WORKER.stop()
                else:
                    # Closing must not cause a lost worker to be resurrected.
                    self._update(WORKER.call(dict(op='close',token=self.token,abort=abort), self.controller))
        finally:
            with self._slot_condition:
                self.closed = True
                self._slot_condition.notify_all()
            self._release_memory()

    def close(self):
        if self.closed: return
        if self.controller.cancel.is_set():
            self.abort(); raise Cancelled('Render cancelled.')
        if self.expected is not None and self.sent != self.expected:
            self.abort(); raise RuntimeError(f'Neural Rendering processed {self.sent} of {self.expected} frames.')
        if not self.sent:
            self.abort(); raise RuntimeError('The input contains no frames.')
        self._finish(False)
        self.completed_frames = self.sent

    def abort(self):
        with contextlib.suppress(WorkerLost): self._finish(True)


def worker_video(source, options, output_dir, controller, progress):
    from dataclasses import replace
    from .disk_paths import prepare_output_dir
    destination = prepare_output_dir(output_dir)
    for attempt in range(2):
        try:
            with tempfile.TemporaryDirectory(prefix='.nr-attempt-',dir=destination) as directory:
                result = WORKER.call(dict(op='video',source=source,options=options,output_dir=directory),
                                     controller, progress=progress)['result']
                rendered = Path(result.output_path).resolve()
                if rendered.parent != Path(directory).resolve():
                    raise ValueError('Worker returned a video outside its attempt directory.')
                target = destination / rendered.name
                # Atomic publish with no replacement of another user's file.
                if os.name == 'nt': os.rename(rendered,target)
                else:
                    os.link(rendered,target); rendered.unlink()
                return replace(result,output_path=str(target))
        except WorkerLost:
            if attempt: raise
            if progress: progress(0, 'Restarting neural worker and retrying video from the beginning')
