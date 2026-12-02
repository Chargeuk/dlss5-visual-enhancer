import struct
import unittest
from types import SimpleNamespace

import numpy as np

from src.core.jobs import Cancelled, JobController
from src.upscale.video.native import FRAME, RTXVideoSession
from src.upscale.image.processor import worker_to_srgb


class FragmentedInput:
    def __init__(self, data, chunk=3):
        self.data = bytearray(data)
        self.chunk = chunk
        self.destinations = []

    def readinto(self, view):
        self.destinations.append(view.obj)
        size = min(len(view), self.chunk, len(self.data))
        view[:size] = self.data[:size]
        del self.data[:size]
        return size


class FragmentedOutput:
    def __init__(self, chunk=3):
        self.data = bytearray()
        self.sources = []
        self.chunk = chunk

    def write(self, view):
        self.sources.append(view.obj)
        size = min(len(view), self.chunk)
        self.data.extend(view[:size])
        return size


def session_for(responses):
    session = RTXVideoSession.__new__(RTXVideoSession)
    session.process = SimpleNamespace(stdin=FragmentedOutput(), stdout=FragmentedInput(responses))
    session.controller = JobController()
    session.closed = False
    session.input_bytes = session.output_bytes = 8
    session.completed_frames = 0
    session.last_results = (0, 0)
    session.timeout = 10
    session.deadline = float('inf')
    def fail():
        if session.controller.cancel.is_set():
            raise Cancelled('cancelled')
        raise RuntimeError('unexpected EOF')
    session._error = fail
    return session


def response(index, payload, vsr=7, hdr=9):
    return struct.pack('<6I', FRAME, index, 0, len(payload), vsr, hdr) + payload


class VSRNativeBuffersTests(unittest.TestCase):
    def test_fragmented_exchange_keeps_wire_order_and_independent_output_buffers(self):
        first = bytes(range(8))
        second = bytes(range(8, 16))
        session = session_for(response(0, first) + response(1, second, 11, 12))
        source = np.arange(8, dtype=np.uint8).reshape(2, 4)
        one = session.process_frame(source)
        two = session.process_frame(source)
        expected = (struct.pack('<3I', FRAME, 0, 8) + source.tobytes() +
                    struct.pack('<3I', FRAME, 1, 8) + source.tobytes())
        self.assertEqual(session.process.stdin.data, expected)
        self.assertTrue(any(obj is source for obj in session.process.stdin.sources))
        self.assertIsInstance(one, bytearray)
        self.assertIsInstance(two, bytearray)
        self.assertIsNot(one, two)
        self.assertEqual(one, first)
        self.assertEqual(two, second)
        self.assertTrue(any(obj is one for obj in session.process.stdout.destinations))
        self.assertTrue(any(obj is two for obj in session.process.stdout.destinations))
        two[0] = 255
        self.assertEqual(one, first)
        self.assertEqual(session.completed_frames, 2)
        self.assertEqual(session.last_results, (11, 12))

    def test_truncated_payload_does_not_advance_frame(self):
        session = session_for(response(0, bytes(range(8)))[:-1])
        with self.assertRaisesRegex(RuntimeError, 'unexpected EOF'):
            session.process_frame(bytes(8))
        self.assertEqual(session.completed_frames, 0)
        self.assertEqual(session.last_results, (0, 0))
        self.assertEqual(session.deadline, float('inf'))

    def test_cancelled_before_exchange_does_not_write(self):
        session = session_for(b'')
        session.controller.cancel.set()
        with self.assertRaises(Cancelled):
            session.process_frame(bytes(8))
        self.assertEqual(session.process.stdin.data, b'')
        self.assertEqual(session.completed_frames, 0)

class VSROwnedConversionTests(unittest.TestCase):
    def test_owned_output_matches_copy_with_and_without_resized_alpha(self):
        original = np.random.default_rng(18).integers(0, 256, (3, 5, 4), dtype=np.uint8).tobytes()
        alpha = np.arange(6, dtype=np.uint8).reshape(2, 3) * 30
        for mask in (None, alpha):
            with self.subTest(alpha=mask is not None):
                owned = bytearray(original)
                expected = worker_to_srgb(original, 5, 3, mask)
                actual = worker_to_srgb(owned, 5, 3, mask, in_place=True)
                np.testing.assert_array_equal(actual, expected)
                self.assertTrue(np.shares_memory(actual, np.frombuffer(owned, dtype=np.uint8)))
                self.assertEqual(bytes(owned), expected.tobytes())

    def test_default_preserves_mutable_input_and_in_place_requires_bytearray(self):
        original = bytes(range(24))
        data = bytearray(original)
        result = worker_to_srgb(data, 3, 2, None)
        self.assertEqual(bytes(data), original)
        self.assertFalse(np.shares_memory(result, np.frombuffer(data, dtype=np.uint8)))
        for borrowed in (original, memoryview(data)):
            with self.subTest(buffer=type(borrowed).__name__):
                with self.assertRaises(TypeError):
                    worker_to_srgb(borrowed, 3, 2, None, in_place=True)

if __name__ == '__main__':
    unittest.main()
