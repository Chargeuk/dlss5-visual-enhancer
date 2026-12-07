import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient

import test_temporal_sequence as temporal
from src.neural_rendering import direct_output, sequence
from src.neural_rendering.image import batch


class StillSession:
    instances = []

    def __init__(self, **kwargs):
        self.render_width, self.render_height = kwargs['output_width'], kwargs['output_height']
        self.inputs = []
        self.bridge_logs = []
        self.diagnostics = SimpleNamespace(memory_path='test')
        self.closed = False
        self.instances.append(self)

    def process(self, *, index, rgba, reset, pts):
        self.inputs.append((index, reset, pts, rgba.copy()))
        result = rgba.copy()
        result[..., 0] += 1
        return result, pts

    def structured_status(self): return {}
    def close(self): self.closed = True
    def abort(self): self.closed = True


class IndependentSequenceTests(unittest.TestCase):
    def setUp(self):
        StillSession.instances = []
        self.upscales = []
        self.stack = __import__('contextlib').ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(sequence, 'processing_gpu_settings', return_value=('auto', 'auto')))
        self.stack.enter_context(patch.object(batch, 'prepare_runtime', return_value=SimpleNamespace(gpus=(), runtime_bundle={})))
        self.stack.enter_context(patch.object(batch, 'resolve_runtime_ai_gpu', return_value={'display_name': 'test'}))
        self.stack.enter_context(patch.object(batch, 'DLSSFrameSession', StillSession))
        self.stack.enter_context(patch.object(batch, 'snapshot_session', return_value=SimpleNamespace()))
        self.stack.enter_context(patch.object(batch, 'verify_feature_18', return_value={}))
        # A nested queue acquisition is a deadlock, so fail immediately if attempted.
        self.stack.enter_context(patch.object(batch, 'active_job', side_effect=AssertionError('nested FIFO lease')))
        def upscale(image, options, **kwargs):
            self.assertTrue(kwargs['_owns_slot'])
            self.upscales.append((image.size, (options.width, options.height)))
            # The real VSR path scales RGB and alpha separately, unlike Pillow's
            # premultiplied RGBA resize, which can quantize transparent colors.
            size = (options.width, options.height)
            with image.convert('RGB') as rgb, rgb.resize(size) as scaled_rgb:
                if image.mode == 'RGBA':
                    with image.getchannel('A') as alpha, alpha.resize(size) as scaled_alpha:
                        with scaled_rgb.convert('RGBA') as result:
                            result.putalpha(scaled_alpha)
                            kwargs['on_image'](result, 'frame')
                else:
                    kwargs['on_image'](scaled_rgb, 'frame')
        self.stack.enter_context(patch.object(sequence, 'upscale_image', side_effect=upscale))
        self.app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', sequence.enhancement_socket)])
        self.setup = dict(version=1, width=128, height=96, target_width=192, target_height=144,
                          channels=4, frame_count=2, parameters={'nr_passes': 2}, independent_iterations=3,
                          frame_limit=2, upload_chunk_bytes=65536)

    def test_validation_and_legacy_omission(self):
        legacy = dict(self.setup)
        legacy.pop('independent_iterations')
        self.assertNotIn('independent_iterations', sequence.validate_setup(legacy))
        for bad in (0, -1, True, 1.0, '2', None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sequence.validate_setup(dict(self.setup, independent_iterations=bad))
        for changes in ({'enable_frame_interpolation': True, 'version': 2},
                        {'gpu_stabilization': True}, {'gpu_interpolation_motion': True},
                        {'parameters': {'shimmer_suppression': .7}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                sequence.validate_setup(dict(self.setup, **changes))

    def test_stream_png_and_raw_reuse_fifo_and_render_each_frame(self):
        for fmt in ('png', 'raw'):
            StillSession.instances = []
            self.upscales.clear()
            setup = dict(self.setup, input_format=fmt)
            with TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(setup)
                ready = socket.receive_json()
                self.assertEqual((ready['independent_iterations'], ready['frame_limit'], ready['upload_chunk_bytes']), (3, 2, 65536))
                for index, color in enumerate((10, 20)):
                    with Image.new('RGBA', (128, 96), (color, 40, 50, 180)) as image:
                        if fmt == 'png':
                            with io.BytesIO() as buffer:
                                image.save(buffer, format='PNG')
                                payload = buffer.getvalue()
                        else:
                            payload = image.tobytes()
                    socket.send_json(dict(type='frame', index=index, bytes=len(payload)))
                    socket.send_bytes(payload)
                    header = socket.receive_json()
                    self.assertEqual(header['type'], 'enhanced')
                    data = bytearray()
                    while len(data) < header['bytes']:
                        data.extend(socket.receive_bytes())
                    with Image.open(io.BytesIO(data)) as result:
                        self.assertEqual((result.size, result.mode, result.getpixel((0, 0))),
                                         ((192, 144), 'RGBA', (color + 3, 40, 50, 180)))
                socket.send_json({'type': 'end'})
                self.assertEqual(socket.receive_json()['type'], 'done')
            self.assertEqual(self.upscales, [((128, 96), (192, 144))] * 2)
            self.assertEqual(len(StillSession.instances), 2)
            for color, session in zip((10, 20), StillSession.instances):
                self.assertTrue(session.closed)
                self.assertEqual(tuple(session.inputs[0][3][0, 0]), (color, 40, 50, 180))
                self.assertEqual([(i, reset, pts) for i, reset, pts, _ in session.inputs],
                                 [(0, True, 0), (1, True, 1), (2, True, 2)])
                self.assertEqual([int(frame[0, 0, 0]) for _, _, _, frame in session.inputs],
                                 list(range(int(session.inputs[0][3][0, 0, 0]), int(session.inputs[0][3][0, 0, 0]) + 3)))

    def test_direct_v3_downscale_preserves_alpha(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            stage = root / ('vts-direct-' + 'a' * 32)
            stage.mkdir()
            (stage / '.vts-probe').write_bytes(b'a' * 32)
            roots = root / 'roots.txt'
            roots.write_text(str(root), encoding='utf8')
            direct = dict(directory=str(stage), probe='a' * 32, prefix='frame', start_sequence=1,
                          format='png', quality=95, compression_level=3, tail_indices=[])
            setup = dict(self.setup, version=3, frame_count=1, target_width=64, target_height=64,
                         downscale_after_merserk=True, direct_output=direct)
            with patch.object(direct_output, 'DIRECT_ROOTS_PATH', roots), TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(setup)
                self.assertEqual(socket.receive_json()['type'], 'direct_ready')
                socket.send_json({'type': 'direct_confirm'})
                self.assertEqual(socket.receive_json()['independent_iterations'], 3)
                payload = temporal.png((10, 40, 50, 180))
                socket.send_json(dict(type='frame', index=0, bytes=len(payload)))
                socket.send_bytes(payload)
                self.assertEqual(socket.receive_json()['type'], 'frame_done')
                socket.send_json({'type': 'end'})
                self.assertEqual(socket.receive_json()['type'], 'done')
            # The existing late-resize path and the image API both use Pillow's
            # RGBA resize, including its premultiplied-alpha rounding.
            with Image.new('RGBA', (128, 96), (13, 40, 50, 180)) as baseline:
                with baseline.resize((64, 64), Image.Resampling.LANCZOS) as resized:
                    expected_pixel = resized.getpixel((0, 0))
            with Image.open(stage / 'frame_000001.png') as image:
                self.assertEqual((image.size, image.mode, image.getpixel((0, 0))),
                                 ((64, 64), 'RGBA', expected_pixel))
            self.assertEqual(tuple(StillSession.instances[0].inputs[0][3][0, 0]), (10, 40, 50, 180))
            self.assertEqual(self.upscales, [])


if __name__ == '__main__':
    unittest.main()
