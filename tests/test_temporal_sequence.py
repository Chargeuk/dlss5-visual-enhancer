import asyncio
import io
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient
from src.neural_rendering import sequence as module
from src.core.jobs import JobController


def png(color, size=(128, 96), mode='RGBA'):
    with Image.new(mode, size, color) as image, io.BytesIO() as buffer:
        image.save(buffer, format='PNG')
        return buffer.getvalue()


class Neural:
    instances = []
    def __init__(self, **kwargs):
        self.settings = kwargs
        self.resets = []
        self.diagnostics = SimpleNamespace(feature_evaluations=0)
        self.closed = False
        self.bridge_logs = []
        self.instances.append(self)
    def process(self, *, index, rgba, reset, pts, motion=None):
        assert index == len(self.resets) and pts == index
        self.resets.append(reset)
        self.diagnostics.feature_evaluations += self.settings['native_settings']['nr_passes']
        return rgba.copy(), pts
    def structured_status(self): return {'temporal_stabilization': {'stabilized_frames': self.resets.count(False)}}
    def close(self): self.closed = True
    def abort(self): self.closed = True


class VSR:
    instances = []
    def __init__(self, width, height, ow, oh, *args, **kwargs):
        self.input_size, self.target = (width,height), (ow,oh)
        self.completed_frames = 0
        self.closed = False
        self.instances.append(self)
    def process_frame(self, rgba):
        self.completed_frames += 1
        with Image.fromarray(rgba) as image, image.resize(self.target) as result:
            return result.tobytes()
    def close(self, **kwargs): self.closed = True


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        Neural.instances, VSR.instances = [], []
        self.setup = dict(version=1,width=128,height=96,target_width=192,target_height=144,
                          channels=4,frame_count=3,parameters={'nr_passes':2,'shimmer_suppression':.7})
        for name,value in [('DLSSFrameSession',Neural),('RTXVideoSession',VSR),
                           ('prepare_runtime',lambda:SimpleNamespace(gpus=[],runtime_bundle={})),
                           ('resolve_runtime_ai_gpu',lambda *a:{'display_name':'test'}),
                           ('processing_gpu_settings',lambda:('auto','auto')),
                           ('probe_capabilities',lambda *a,**k:None),('verify_feature_18',lambda *a:None)]:
            patcher=patch.object(module,name,value); patcher.start(); self.addCleanup(patcher.stop)

    def test_raw_pixels_match_png_for_rgb_rgba_and_resize(self):
        rng = np.random.default_rng(123)
        for channels in (3, 4):
            for target in ((128, 96), (64, 64)):
                with self.subTest(channels=channels, target=target):
                    pixels = rng.integers(0, 256, (96, 128, channels), dtype=np.uint8)
                    setup = dict(self.setup, channels=channels, target_width=target[0], target_height=target[1])
                    stream = module.EnhancementSequence(setup, JobController())
                    with Image.fromarray(pixels) as image, io.BytesIO() as output:
                        image.save(output, format='PNG')
                        png_pixels = stream.decode_prepare(output.getvalue())
                    with patch.object(module.Image, 'open', side_effect=AssertionError('PNG decode used')):
                        raw_pixels = stream.raw_prepare(pixels.tobytes())
                    np.testing.assert_array_equal(raw_pixels, png_pixels)
                    with self.assertRaisesRegex(ValueError, 'raw payload'):
                        stream.raw_prepare(pixels.tobytes()[:-1])

    def test_input_format_validation(self):
        self.assertNotIn('input_format', module.validate_setup(self.setup))
        for name in ('png', 'raw'):
            self.assertEqual(module.validate_setup(dict(self.setup, input_format=name))['input_format'], name)
        for bad in ('RAW', '', None, 1, []):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, 'input_format'):
                module.validate_setup(dict(self.setup, input_format=bad))
        with self.assertRaisesRegex(ValueError, 'channels'):
            module.validate_setup(dict(self.setup, input_format='raw', channels=3.0))

    def test_upload_chunk_size_validation(self):
        for version in (1, 2, 3):
            base = dict(self.setup, version=version)
            if version == 3:
                base['direct_output'] = {}
            self.assertNotIn('upload_chunk_bytes', module.validate_setup(base))
            for size in (1, module.CHUNK_BYTES, module.MAX_UPLOAD_CHUNK_BYTES):
                self.assertEqual(module.validate_setup(dict(base, upload_chunk_bytes=size))['upload_chunk_bytes'], size)
            for bad in (True, False, 0, -1, module.MAX_UPLOAD_CHUNK_BYTES + 1, 1.5, '1024', None):
                with self.subTest(version=version, value=bad), self.assertRaisesRegex(ValueError, 'upload_chunk_bytes'):
                    module.validate_setup(dict(base, upload_chunk_bytes=bad))

    def test_negotiated_upload_chunks_for_png_and_raw(self):
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', module.enhancement_socket)])
        pixels = np.random.default_rng(123).integers(0, 256, (300, 300, 4), dtype=np.uint8)
        with Image.fromarray(pixels) as image, io.BytesIO() as output:
            image.save(output, format='PNG')
            png_data = output.getvalue()
        for fmt, data in (('png', png_data), ('raw', pixels.tobytes())):
            self.assertGreater(len(data), module.CHUNK_BYTES)
            setup = dict(self.setup, width=300, height=300, target_width=300, target_height=300,
                         frame_count=1, enable_neural_rendering=False, parameters={}, input_format=fmt,
                         upload_chunk_bytes=len(data))
            with self.subTest(format=fmt), TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(setup)
                ready = socket.receive_json()
                self.assertEqual(ready['upload_chunk_bytes'], len(data))
                self.assertEqual(ready['chunk_bytes'], module.CHUNK_BYTES)
                socket.send_json(dict(type='frame', index=0, bytes=len(data)))
                socket.send_bytes(data)
                header = socket.receive_json()
                self.assertEqual(header['type'], 'enhanced')
                received = bytearray()
                while len(received) < header['bytes']:
                    part = socket.receive_bytes()
                    self.assertLessEqual(len(part), module.CHUNK_BYTES)
                    received.extend(part)
                with Image.open(io.BytesIO(received)) as result:
                    np.testing.assert_array_equal(np.asarray(result), pixels)
                socket.send_json(dict(type='end'))
                self.assertEqual(socket.receive_json()['type'], 'done')

    def test_upload_chunk_limit_and_payload_overrun_rejected(self):
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', module.enhancement_socket)])
        for fmt in ('png', 'raw'):
            for case in ('default', 'negotiated', 'overrun', 'empty'):
                setup = dict(self.setup, width=300, height=300, target_width=300, target_height=300,
                             frame_count=1, enable_neural_rendering=False, parameters={}, input_format=fmt)
                if case != 'default':
                    setup['upload_chunk_bytes'] = 300000
                size = 300 * 300 * 4 if fmt == 'raw' else 300000
                if case == 'default':
                    chunk = bytes(module.CHUNK_BYTES + 1)
                elif case == 'negotiated':
                    chunk = bytes(300001)
                elif case == 'overrun':
                    size = 100 if fmt == 'png' else size
                    chunk = bytes(101) if fmt == 'png' else bytes(300000)
                else:
                    chunk = b''
                with self.subTest(format=fmt, case=case), TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                    socket.send_json(setup)
                    ready = socket.receive_json()
                    self.assertEqual('upload_chunk_bytes' in ready, case != 'default')
                    socket.send_json(dict(type='frame', index=0, bytes=size))
                    socket.send_bytes(chunk)
                    if case == 'overrun' and fmt == 'raw':
                        socket.send_bytes(bytes(size - len(chunk) + 1))
                    error = socket.receive_json()
                    self.assertEqual(error['type'], 'error')
                    self.assertIn(fmt.upper() + ' chunk length', error['message'])

    def test_raw_socket_order_credits_and_decoder_bypass(self):
        class ObservedBudget(module._FrameBudget):
            instances = []
            def __init__(self, *args):
                super().__init__(*args)
                self.instances.append(self)
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', module.enhancement_socket)])
        setup = dict(self.setup, input_format='raw', target_width=128, target_height=96,
                     frame_count=3, frame_limit=1, enable_neural_rendering=False, parameters={})
        payloads = []
        with patch.object(module, '_FrameBudget', ObservedBudget), \
             patch.object(module.EnhancementSequence, 'decode_prepare', side_effect=AssertionError('PNG decode used')), \
             patch.object(module.app_log, 'info') as log, TestClient(app) as client, \
             client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup)
            ready = socket.receive_json()
            self.assertEqual((ready['input_format'], ready['frame_limit']), ('raw', 1))
            for index in range(3):
                data = bytes([index * 50, 60, 70, 180]) * (128 * 96)
                socket.send_json(dict(type='frame', index=index, bytes=len(data)))
                socket.send_bytes(data[:100]); socket.send_bytes(data[100:])
                header = socket.receive_json()
                self.assertEqual((header['type'], header['index']), ('enhanced', index))
                payload = bytearray()
                while len(payload) < header['bytes']:
                    payload.extend(socket.receive_bytes())
                payloads.append(bytes(payload))
            socket.send_json(dict(type='end'))
            self.assertEqual(socket.receive_json()['type'], 'done')
        self.assertEqual(ObservedBudget.instances[-1].frames, 0)
        self.assertLessEqual(ObservedBudget.instances[-1].peak_frames, 1)
        lines = [call.args[1] for call in log.call_args_list]
        self.assertTrue(any('raw_in_bytes=147456' in line for line in lines))
        self.assertTrue(any('raw_prepare=' in line for line in lines))
        for index, payload in enumerate(payloads):
            with Image.open(io.BytesIO(payload)) as result:
                self.assertEqual(result.getpixel((0, 0)), (index * 50, 60, 70, 180))

    def test_raw_socket_rejects_wrong_length_before_payload(self):
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', module.enhancement_socket)])
        setup = dict(self.setup, input_format='raw', target_width=128, target_height=96,
                     frame_count=1, enable_neural_rendering=False, parameters={})
        with TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup)
            self.assertEqual(socket.receive_json()['input_format'], 'raw')
            socket.send_json(dict(type='frame', index=0, bytes=128 * 96 * 4 - 1))
            error = socket.receive_json()
            self.assertEqual(error['type'], 'error')
            self.assertIn('RAW payload length', error['message'])

    def test_late_resize_geometry_validation_and_budget(self):
        base = dict(self.setup, width=128, height=216, target_width=192, target_height=108,
                    downscale_after_merserk=True)
        for crop, expected in [('disabled', (192, 216)), ('center', (192, 324))]:
            setup = module.validate_setup(dict(base, downscale_crop=crop))
            self.assertEqual(module._processing_size(setup), expected)
            subject = module.EnhancementSequence(setup, JobController())
            self.assertEqual(subject.target, expected)
            self.assertGreaterEqual(module._FrameBudget(setup, 1).per_frame_bytes,
                                    module._FrameBudget(dict(setup, downscale_after_merserk=False), 1).per_frame_bytes)
        for changes in (dict(downscale_after_merserk='yes'), dict(downscale_crop='bad'),
                        dict(target_width=192, target_height=216)):
            with self.assertRaises(ValueError):
                module.validate_setup(dict(base, **changes))
        # A valid input and final size can nevertheless produce an oversized cover.
        with self.assertRaises(ValueError):
            module.validate_setup(dict(base, width=1, height=16384, target_width=16384, target_height=1,
                                       downscale_crop='center', enable_neural_rendering=False, parameters={}))

    def test_center_resize_preserves_full_same_aspect_and_crops_before_scaling(self):
        for source_size, target_size, box in [((128, 96), (64, 48), (0, 0, 128, 96)),
                                               ((128, 96), (64, 36), (0, 12, 128, 84))]:
            with self.subTest(source=source_size, target=target_size):
                setup = dict(self.setup, width=source_size[0], height=source_size[1],
                             target_width=target_size[0], target_height=target_size[1],
                             downscale_after_merserk=True, downscale_crop='center')
                subject = module.EnhancementSequence(setup, JobController())
                y, x = np.indices((source_size[1], source_size[0]))
                source = np.stack((x, y, x + y, np.full_like(x, 180)), axis=-1).astype(np.uint8)
                actual, cut = subject.final_resize((source, False), 0)
                with Image.fromarray(source) as image, image.crop(box) as crop:
                    with crop.resize(target_size, Image.Resampling.LANCZOS) as expected:
                        reference = np.asarray(expected)
                        if box == (0, 0, *source_size):
                            np.testing.assert_array_equal(actual, reference)
                        else:
                            # PIL fit and crop-then-resize can round filter weights one level apart.
                            error = np.abs(actual.astype(np.int16) - reference.astype(np.int16))
                            self.assertLessEqual(int(error.max()), 1)
                self.assertFalse(cut)

    def test_late_resize_protocol_one_websocket_preserves_alpha(self):
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', module.enhancement_socket)])
        for crop, processing in [('disabled', (192, 216)), ('center', (192, 324))]:
            with self.subTest(crop=crop), TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                setup = dict(self.setup, width=128, height=216, target_width=192, target_height=108,
                             frame_count=1, downscale_after_merserk=True, downscale_crop=crop)
                socket.send_json(setup)
                ready = socket.receive_json()
                self.assertEqual((ready['type'], ready['width'], ready['height'], ready['downscale_after_merserk']),
                                 ('ready', 192, 108, True))
                data = png((20, 30, 40, 180), size=(128, 216))
                socket.send_json(dict(type='frame', index=0, bytes=len(data)))
                socket.send_bytes(data)
                header = socket.receive_json()
                self.assertEqual((header['type'], header['index']), ('enhanced', 0))
                payload = bytearray()
                while len(payload) < header['bytes']:
                    payload.extend(socket.receive_bytes())
                with Image.open(io.BytesIO(payload)) as image:
                    self.assertEqual((image.size, image.mode, image.getpixel((0, 0))[3]), ((192, 108), 'RGBA', 180))
                socket.send_json(dict(type='end'))
                self.assertEqual(socket.receive_json()['type'], 'done')
                self.assertEqual(VSR.instances[-1].target, processing)
                self.assertEqual((Neural.instances[-1].settings['input_width'], Neural.instances[-1].settings['input_height']), processing)

    def test_persistent_sessions_history_cuts_passes_and_alpha(self):
        stream=module.EnhancementSequence(module.validate_setup(self.setup),JobController())
        stream.open()
        for index,color in enumerate([(20,20,20,180),(22,22,22,180),(245,245,245,180)]):
            data,cut=stream.push(png(color),index)
            self.assertEqual(cut,index==2)
            with Image.open(io.BytesIO(data)) as result:
                self.assertEqual(result.size,(192,144))
                self.assertEqual(result.getpixel((0,0))[3],180)
        stream.close()
        self.assertEqual(len(Neural.instances),1)
        self.assertEqual(len(VSR.instances),1)
        self.assertEqual(Neural.instances[0].resets,[True,False,True])
        self.assertEqual(stream.stats['neural_evaluations'],6)
        self.assertEqual(stream.stats['scene_cuts'],1)
        self.assertEqual(stream.stats['vsr_frames'],3)
        self.assertTrue(Neural.instances[0].closed and VSR.instances[0].closed)

    def test_stage_timings_and_optional_neural_snapshot(self):
        stream=module.EnhancementSequence(self.setup,JobController())
        stream.open()
        stream.neural.process_timings={'evaluation_wait_seconds':1.25, 'input_transfer_seconds':.5,
                                       'optical_flow_seconds':.1, 'stabilization_seconds':.2}
        stream.push(png((20,20,20,180)),0)
        stream.close()
        for name in ('png_decode','input_prepare','guides','vsr_convert','vsr_native','neural_worker','png_encode'):
            self.assertGreater(stream.timings.stages[name][0],0)
        self.assertEqual(stream.timings.worker_timings['evaluation_wait_seconds'],1.25)
        self.assertEqual(stream.timings.worker_timings['optical_flow_seconds'],.1)
        self.assertGreater(stream.stats['temporal']['optical_flow_seconds'], .1)
        self.assertNotIn('input_conversion_seconds',stream.timings.worker_timings)

    def test_packing_uses_source_guides_and_is_bypassed_without_vsr(self):
        stream=module.EnhancementSequence(self.setup,JobController())
        stream.open()
        seen=[]
        original=stream.guides.process
        def observe(rgba):
            seen.append((rgba.shape,int(rgba[0,0,0])))
            return original(rgba)
        with patch.object(stream.guides,'process',side_effect=observe):
            stream.push(png((20,20,20,180)),0)
            stream.push(png((245,245,245,180)),1)
        stream.close()
        self.assertEqual(seen,[((96,128,4),20),((96,128,4),245)])
        self.assertEqual(Neural.instances[-1].resets,[True,True])
        setup=dict(self.setup,target_width=128,target_height=96,frame_count=1)
        stream=module.EnhancementSequence(setup,JobController()); stream.open()
        with patch.object(module,'srgb_to_worker',side_effect=AssertionError('unexpected VSR packing')):
            stream.push(png((20,20,20,180)),0)
        stream.close()

    def test_vsr_output_conversion_restores_alpha_and_bypasses_without_vsr(self):
        stream=module.EnhancementSequence(self.setup,JobController()); stream.open()
        rgba=stream.decode_prepare(png((20,20,20,180)))
        packed=stream.pack_prepared(rgba,0)
        value=stream.run_vsr(packed,0)
        restored,guide=stream.unpack_vsr(value,0)
        self.assertEqual(restored.shape,(144,192,4))
        self.assertTrue(np.all(restored[...,3]==180))
        self.assertTrue(guide.reset)
        stream.push_pixels_unpacked((restored,guide),0)
        stream.close()
        setup=dict(self.setup,target_width=128,target_height=96,frame_count=1)
        stream=module.EnhancementSequence(setup,JobController()); stream.open()
        with patch.object(module,'worker_to_srgb',side_effect=AssertionError('unexpected VSR conversion')):
            stream.push(png((20,20,20,180)),0)
        stream.close()

    def test_neural_only_skips_vsr_and_new_sequence_starts_fresh(self):
        for _ in range(2):
            setup=dict(self.setup,target_width=128,target_height=96,frame_count=1)
            stream=module.EnhancementSequence(module.validate_setup(setup),JobController())
            stream.open(); stream.push(png((20,20,20,255)),0); stream.close()
        self.assertFalse(VSR.instances)
        self.assertEqual([session.resets for session in Neural.instances],[[True],[True]])

    def test_gpu_backend_falls_back_before_first_output_and_never_midstream(self):
        class FailingNeural(Neural):
            def process(self, *, index, rgba, reset, pts, motion=None):
                if self.settings.get("gpu_stabilization") and index == self.failure_index:
                    raise RuntimeError("native stabilization unavailable")
                return super().process(index=index, rgba=rgba, reset=reset, pts=pts, motion=motion)
        setup = dict(self.setup, gpu_stabilization=True)
        with patch.object(module, "DLSSFrameSession", FailingNeural):
            FailingNeural.failure_index = 0
            stream = module.EnhancementSequence(module.validate_setup(setup), JobController())
            stream.open()
            self.assertEqual(stream.stabilization_backend, "native_gpu_residual")
            stream.push(png((20,20,20,255)), 0)
            self.assertEqual(stream.stabilization_backend, "host_final_composed_residual")
            self.assertIn("unavailable", stream.stabilization_fallback_reason)
            self.assertTrue(Neural.instances[-2].closed)
            self.assertNotIn("gpu_stabilization", Neural.instances[-1].settings)
            stream.close()
            FailingNeural.failure_index = 1
            stream = module.EnhancementSequence(setup, JobController()); stream.open()
            stream.push(png((20,20,20,255)), 0)
            with self.assertRaisesRegex(RuntimeError, "restart the sequence"):
                stream.push(png((21,21,21,255)), 1)
            stream.close(abort=True)

    def test_split_shared_host_flow_is_allocated_only_when_needed_and_on_fallback(self):
        with patch.object(module, "RemoteFrameSession", Neural):
            for shimmer, gpu, expected in ((0, False, False), (.7, False, True), (.7, True, False)):
                with self.subTest(shimmer=shimmer, gpu=gpu):
                    setup = dict(self.setup, target_width=128, target_height=96,
                                 parameters={'nr_passes': 2, 'shimmer_suppression': shimmer},
                                 gpu_stabilization=gpu)
                    stream = module.EnhancementSequence(setup, JobController())
                    stream._socket_pipeline = True
                    stream.open()
                    self.assertEqual(stream.neural.settings['external_host_flow'], expected)
                    if gpu:
                        old = stream.neural
                        stream._fallback_stabilization(RuntimeError('GPU unavailable'))
                        self.assertTrue(old.closed)
                        self.assertTrue(stream.neural.settings['external_host_flow'])
                        self.assertNotIn('gpu_stabilization', stream.neural.settings)
                    stream.close(abort=True)
            stream = module.EnhancementSequence(dict(self.setup, parameters={'nr_passes': 2}), JobController())
            stream.open()
            self.assertTrue(stream.neural.settings['external_host_flow'])
            stream.close(abort=True)

    def test_gpu_setup_is_boolean_and_independent_of_protocol(self):
        for version in (1, 2):
            self.assertTrue(module.validate_setup(dict(self.setup, version=version, gpu_stabilization=True))["gpu_stabilization"])
        with self.assertRaisesRegex(ValueError, "gpu_stabilization"):
            module.validate_setup(dict(self.setup, gpu_stabilization=1))

    def test_frame_limit_validation_for_all_protocols(self):
        for version in (1, 2, 3):
            base = dict(self.setup, version=version)
            if version == 3:
                base['direct_output'] = {}
            self.assertNotIn('frame_limit', module.validate_setup(base))
            for limit in (0, 2, 10, 10**100):
                self.assertEqual(module.validate_setup(dict(base, frame_limit=limit))['frame_limit'], limit)
            for limit in (True, False, -1, 1.0, None, '10'):
                with self.subTest(version=version, limit=limit), self.assertRaisesRegex(ValueError, 'frame_limit'):
                    module.validate_setup(dict(base, frame_limit=limit))

    def test_rejects_hdr_outer_iterations_bad_dimensions_and_wrong_png(self):
        for override in [dict(parameters={'iterations':2}),dict(parameters={'nr_passes':5}),
                         dict(channels=2),dict(target_width=32),dict(width=True)]:
            with self.subTest(override=override),self.assertRaises(ValueError):
                module.validate_setup(dict(self.setup,**override))
        stream=module.EnhancementSequence(self.setup,JobController())
        with self.assertRaises(ValueError): stream.push(png('red',mode='RGB'),0)
        with self.assertRaises(ValueError): stream.push(png('red'),1)


RealEnhancementSequence = module.EnhancementSequence


class FakeSequence:
    instances=[]
    block=False
    fail=False
    def __init__(self,setup,controller):
        self.controller=controller; self.stats={'frames':0}
        self.closed=threading.Event(); self.entered=threading.Event(); self.threads=[]
        self.instances.append(self)
    def open(self): self.threads.append(threading.get_ident())
    def open_vsr(self): pass
    def open_without_vsr(self): self.open()
    def open_neural(self): pass
    def open_after_neural(self): self.open_without_vsr()
    def decode_prepare(self,data): return data
    def pack_prepared(self,data,index): return data
    def run_vsr(self,data,index): return data
    def unpack_vsr(self,data,index): return data
    def run_neural(self,data,index): return data
    def run_interpolation(self,data,index): return data
    def push_neural(self,data,index): return self.push_unpacked(data,index)
    def push_unpacked(self,data,index): return self.push_vsr(data,index)
    def push_vsr(self,data,index): return self.push_packed(data,index)
    def push_packed(self,data,index): return self.push(data,index)
    def close_without_vsr(self,**kwargs): self.close(**kwargs)
    def close_after_neural(self,**kwargs): self.close_without_vsr(**kwargs)
    def close_neural(self,**kwargs): pass
    def close_vsr(self,**kwargs): pass
    def push(self,data,index):
        self.threads.append(threading.get_ident()); self.entered.set()
        if self.fail: raise RuntimeError('test renderer failure')
        if self.block: self.controller.cancel.wait(3)
        self.stats['frames']+=1
        return bytes(data),False
    def close(self,**kwargs):
        self.threads.append(threading.get_ident()); self.closed.set()


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_frame_and_byte_reservations_bound_admission_and_cancel_cleanly(self):
        setup=dict(width=128,height=96,target_width=192,target_height=144)
        budget=module._FrameBudget(dict(setup,frame_limit=2), 4)
        self.assertGreater(budget.history_bytes,0)
        self.assertEqual(budget.limit_bytes,budget.history_bytes+2*budget.per_frame_bytes)
        await budget.acquire(); await budget.acquire()
        waiting=asyncio.create_task(budget.acquire())
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        self.assertEqual(budget.frames,2)
        self.assertEqual(budget.peak_bytes,budget.limit_bytes)
        budget.release()
        await waiting
        self.assertEqual(budget.frames,2)
        blocked=asyncio.create_task(budget.acquire())
        await asyncio.sleep(0)
        blocked.cancel()
        with self.assertRaises(asyncio.CancelledError): await blocked
        budget.release(); budget.release()
        self.assertEqual(budget.frames,0)
        larger=module._FrameBudget(dict(setup,target_width=384,target_height=288,frame_limit=2),8)
        self.assertGreater(larger.limit_bytes,budget.limit_bytes)
        # Length is irrelevant to both per-frame and persistent-history budgets.
        self.assertEqual(module._FrameBudget(dict(setup,frame_count=1),4).limit_bytes,
                         module._FrameBudget(dict(setup,frame_count=1000000),4).limit_bytes)



class SocketTests(unittest.TestCase):
    def setUp(self):
        FakeSequence.instances=[]; FakeSequence.block=False; FakeSequence.fail=False
        patcher=patch.object(module,'EnhancementSequence',FakeSequence); patcher.start(); self.addCleanup(patcher.stop)
        self.client=TestClient(Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',module.enhancement_socket)]))
        self.setup=dict(version=1,width=128,height=96,target_width=128,target_height=96,channels=4,frame_count=2)
        self.png=png((50,60,70,180))
    def connect(self): return self.client.websocket_connect('/vts/enhance_sequence')
    def send_frame(self,socket,index):
        socket.send_json(dict(type='frame',index=index,bytes=len(self.png)))
        socket.send_bytes(self.png[:10]); socket.send_bytes(self.png[10:])

    def test_diagnostics_report_v1_bytes_counts_and_error_without_protocol_changes(self):
        with patch.object(module.app_log,'info') as log:
            with self.connect() as socket:
                socket.send_json(self.setup); socket.receive_json()
                for i in range(2):
                    self.send_frame(socket,i); socket.receive_json(); socket.receive_bytes()
                socket.send_json(dict(type='end'))
                self.assertEqual(socket.receive_json()['type'],'done')
        lines=[call.args[1] for call in log.call_args_list]
        self.assertTrue(any('start' in line for line in lines))
        end=next(line for line in lines if 'end status=complete' in line)
        self.assertIn('received=2/2 processed=2 sent=2/2',end)
        self.assertIn(f'png_in_bytes={2*len(self.png)}',end)
        self.assertIn(f'png_out_bytes={2*len(self.png)}',end)
        self.assertNotIn('first_output_s=none',end)
        self.assertTrue(any('stage_wall_s=total/count/max' in line and 'input_wait=' in line for line in lines))
        ids={line.split()[0] for line in lines}
        self.assertEqual(len(ids),1)
        self.assertTrue(all(len(line)<300 for line in lines))
        FakeSequence.fail=True
        with patch.object(module.app_log,'info') as log:
            with self.connect() as socket:
                socket.send_json(self.setup); socket.receive_json(); self.send_frame(socket,0)
                self.assertEqual(socket.receive_json()['type'],'error')
        lines=[call.args[1] for call in log.call_args_list]
        end=next(line for line in lines if 'end status=error' in line)
        self.assertIn('processed=0 sent=0/2',end)
        self.assertIn('first_output_s=none',end)
        self.assertTrue(FakeSequence.instances[-1].closed.is_set())

    def test_limits_and_natural_pipeline_saturation_and_cleanup(self):
        class ObservedBudget(module._FrameBudget):
            instances = []
            def __init__(self, *args):
                super().__init__(*args)
                self.instances.append(self)
        original_send = module.WebSocket.send_json
        results = {}
        # Block the production output sender while enough frames are offered to fill
        # every handoff. Compare two clip lengths to detect clip-sized accumulation.
        for limit, count, disconnect in ((2, 30, False), (10, 30, False),
                                         (0, 30, False), (0, 60, False),
                                         (100, 60, False), (2, 30, True), (0, 30, True)):
            with self.subTest(limit=limit, count=count, disconnect=disconnect):
                gate = threading.Event()
                output_blocked = threading.Event()
                logged_peak = threading.Event()
                def observe_log(tag, message):
                    if 'receive_peak ' in message: logged_peak.set()
                async def delayed_send(socket, message):
                    if message.get('type') == 'enhanced':
                        output_blocked.set()
                        await asyncio.to_thread(gate.wait, 10)
                    return await original_send(socket, message)
                ObservedBudget.instances = []
                with patch.object(module, '_FrameBudget', ObservedBudget), \
                     patch.object(module.WebSocket, 'send_json', new=delayed_send), \
                     patch.object(module.app_log, 'info', side_effect=observe_log) as log:
                    try:
                        with self.connect() as socket:
                            socket.send_json(dict(self.setup, frame_count=count, frame_limit=limit))
                            self.assertEqual(socket.receive_json()['frame_limit'], limit)
                            for index in range(count): self.send_frame(socket, index)
                            self.assertTrue(output_blocked.wait(5))
                            budget = ObservedBudget.instances[-1]
                            deadline = time.monotonic() + 5
                            last = -1
                            stable_since = time.monotonic()
                            while time.monotonic() < deadline:
                                current = budget.frames
                                if current != last:
                                    last, stable_since = current, time.monotonic()
                                if time.monotonic() - stable_since > .3:
                                    break
                                time.sleep(.01)
                            else: self.fail('pipeline did not saturate')
                            if limit in (2, 10): self.assertEqual(budget.frames, limit)
                            else: self.assertGreater(budget.frames, 10)
                            results[(limit, count, disconnect)] = budget.frames
                            gate.set()
                            if not disconnect:
                                for index in range(count):
                                    self.assertEqual(socket.receive_json()['index'], index)
                                    self.assertEqual(socket.receive_bytes(), self.png)
                                socket.send_json(dict(type='end'))
                                self.assertEqual(socket.receive_json()['type'], 'done')
                    finally:
                        gate.set()
                    self.assertTrue(FakeSequence.instances[-1].closed.wait(5))
                    if not disconnect: self.assertTrue(logged_peak.wait(5))
                    deadline = time.monotonic() + 5
                    while budget.frames and time.monotonic() < deadline: time.sleep(.01)
                    self.assertEqual(budget.frames, 0)
                    lines = [call.args[1] for call in log.call_args_list]
                    if not disconnect:
                        self.assertTrue(any('receive_peak ' in line and 'remaining=0' in line for line in lines))
                        self.assertTrue(any('remaining_items=0 remaining_bytes=0' in line for line in lines))
                    for line in lines:
                        if 'queue=' in line and 'peak_items=' in line:
                            self.assertLessEqual(int(line.split('peak_items=')[1].split()[0]), 1)
        self.assertEqual(results[(0, 30, False)], results[(0, 60, False)])
        self.assertEqual(results[(0, 60, False)], results[(100, 60, False)])

    def test_default_ready_keeps_wire_shape_and_uses_ten(self):
        class ObservedBudget(module._FrameBudget):
            instances = []
            def __init__(self, *args):
                super().__init__(*args)
                self.instances.append(self)
        with patch.object(module, '_FrameBudget', ObservedBudget):
            with self.connect() as socket:
                socket.send_json(self.setup)
                self.assertNotIn('frame_limit', socket.receive_json())
                self.assertEqual(ObservedBudget.instances[-1].frame_limit, 10)

    def test_slow_processing_bounds_admission_and_drains_after_disconnect(self):
        class BlockedSequence(FakeSequence):
            release=threading.Event()
            def push(self,data,index):
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5): raise RuntimeError('test timeout')
                return super().push(data,index)
        class ObservedBudget(module._FrameBudget):
            instances=[]
            blocked=threading.Event()
            def __init__(self,*args):
                super().__init__(*args); self.instances.append(self)
            async def acquire(self):
                if self._credits.locked(): self.blocked.set()
                await super().acquire()
        for disconnect in (False,True):
            with self.subTest(disconnect=disconnect):
                FakeSequence.instances=[]; ObservedBudget.instances=[]
                ObservedBudget.blocked.clear(); BlockedSequence.release.clear()
                with patch.object(module,'EnhancementSequence',BlockedSequence), \
                     patch.object(module,'_FrameBudget',ObservedBudget):
                    try:
                        with self.connect() as socket:
                            socket.send_json(dict(self.setup,frame_count=3,frame_limit=2)); socket.receive_json()
                            for index in range(3): self.send_frame(socket,index)
                            self.assertTrue(BlockedSequence.instances[-1].entered.wait(2))
                            self.assertTrue(ObservedBudget.blocked.wait(2))
                            budget=ObservedBudget.instances[-1]
                            self.assertEqual(budget.frames,2)
                            self.assertLessEqual(budget.peak_bytes,budget.limit_bytes)
                            BlockedSequence.release.set()
                            if not disconnect:
                                for index in range(3):
                                    self.assertEqual(socket.receive_json()['index'],index)
                                    self.assertEqual(socket.receive_bytes(),self.png)
                                socket.send_json(dict(type='end'))
                                self.assertEqual(socket.receive_json()['type'],'done')
                    finally:
                        BlockedSequence.release.set()
                    self.assertTrue(BlockedSequence.instances[-1].closed.wait(3))
                    self.assertEqual(ObservedBudget.instances[-1].frames,0)
                    self.assertLessEqual(ObservedBudget.instances[-1].peak_frames,2)

    def test_final_resize_four_workers_order_and_failure_cleanup(self):
        class ResizeSequence(FakeSequence):
            def final_resize(self, value, index):
                self.entered_jobs[index].set()
                if not self.release_jobs[index].wait(10): raise RuntimeError('resize test timeout')
                self.finished_jobs[index].set()
                if self.fail_resize and index == 0: raise RuntimeError('resize test failure')
                return value
        class ObservedBudget(module._FrameBudget):
            instances = []
            def __init__(self, *args):
                super().__init__(*args); self.instances.append(self)
        for fail in (False, True):
            with self.subTest(fail=fail):
                FakeSequence.instances = []; ObservedBudget.instances = []
                ResizeSequence.entered_jobs = [threading.Event() for _ in range(4)]
                ResizeSequence.release_jobs = [threading.Event() for _ in range(4)]
                ResizeSequence.finished_jobs = [threading.Event() for _ in range(4)]
                ResizeSequence.fail_resize = fail
                with patch.object(module, 'EnhancementSequence', ResizeSequence), \
                     patch.object(module, '_FrameBudget', ObservedBudget), \
                     patch.object(module.app_log, 'info') as log:
                    try:
                        with self.connect() as socket:
                            socket.send_json(dict(self.setup, frame_count=4, frame_limit=4,
                                                  target_width=64, target_height=48,
                                                  downscale_after_merserk=True))
                            socket.receive_json()
                            payloads = [png((20 + index, 60, 70, 180)) for index in range(4)]
                            for index, payload in enumerate(payloads):
                                socket.send_json(dict(type='frame', index=index, bytes=len(payload)))
                                socket.send_bytes(payload)
                            for event in ResizeSequence.entered_jobs:
                                self.assertTrue(event.wait(5), 'four resize jobs did not overlap')
                            self.assertEqual(ObservedBudget.instances[-1].frames, 4)
                            if fail:
                                ResizeSequence.release_jobs[0].set()
                                self.assertTrue(ResizeSequence.instances[-1].controller.cancel.wait(5))
                                self.assertFalse(ResizeSequence.instances[-1].closed.is_set())
                                self.assertIn(ObservedBudget.instances[-1].frames, (3, 4))
                                order = (3, 2, 1)
                            else:
                                order = (3, 2, 1, 0)
                            for index in order:
                                ResizeSequence.release_jobs[index].set()
                                self.assertTrue(ResizeSequence.finished_jobs[index].wait(5))
                            if fail:
                                message = socket.receive_json()
                                self.assertEqual(message['type'], 'error')
                                self.assertIn('resize test failure', message['message'])
                            else:
                                for index in range(4):
                                    self.assertEqual(socket.receive_json()['index'], index)
                                    self.assertEqual(socket.receive_bytes(), payloads[index])
                                socket.send_json(dict(type='end'))
                                self.assertEqual(socket.receive_json()['type'], 'done')
                    finally:
                        for event in ResizeSequence.release_jobs: event.set()
                    self.assertTrue(ResizeSequence.instances[-1].closed.wait(5))
                    self.assertEqual(ObservedBudget.instances[-1].frames, 0)
                    self.assertLessEqual(ObservedBudget.instances[-1].peak_frames, 4)
                    self.assertTrue(any('final_resize_pool workers=4 window=4 peak_jobs=4' in call.args[1]
                                        for call in log.call_args_list))

    def test_four_decode_workers_overlap_and_preserve_order(self):
        payloads = [png((20 + index, 60, 70, 180)) for index in range(4)]
        class DecodeSequence(FakeSequence):
            entered_jobs = [threading.Event() for _ in range(4)]
            release_jobs = [threading.Event() for _ in range(4)]
            finished_jobs = [threading.Event() for _ in range(4)]
            def decode_prepare(self, data):
                index = payloads.index(bytes(data))
                self.entered_jobs[index].set()
                if not self.release_jobs[index].wait(10): raise RuntimeError('decode test timeout')
                self.finished_jobs[index].set()
                return data
        class ObservedBudget(module._FrameBudget):
            instances = []
            def __init__(self, *args):
                super().__init__(*args); self.instances.append(self)
        with patch.object(module, 'EnhancementSequence', DecodeSequence), \
             patch.object(module, '_FrameBudget', ObservedBudget), \
             patch.object(module.app_log, 'info') as log:
            try:
                with self.connect() as socket:
                    socket.send_json(dict(self.setup, frame_count=4, frame_limit=4))
                    socket.receive_json()
                    for index, payload in enumerate(payloads):
                        socket.send_json(dict(type='frame', index=index, bytes=len(payload)))
                        socket.send_bytes(payload)
                    for event in DecodeSequence.entered_jobs:
                        self.assertTrue(event.wait(5), 'four decode jobs did not overlap')
                    self.assertEqual(ObservedBudget.instances[-1].frames, 4)
                    for index in (3, 2, 1, 0):
                        DecodeSequence.release_jobs[index].set()
                        self.assertTrue(DecodeSequence.finished_jobs[index].wait(5))
                    for index in range(4):
                        self.assertEqual(socket.receive_json()['index'], index)
                        self.assertEqual(socket.receive_bytes(), payloads[index])
                    socket.send_json(dict(type='end'))
                    self.assertEqual(socket.receive_json()['type'], 'done')
            finally:
                for event in DecodeSequence.release_jobs: event.set()
            self.assertTrue(DecodeSequence.instances[-1].closed.wait(5))
            self.assertEqual(ObservedBudget.instances[-1].frames, 0)
            self.assertLessEqual(ObservedBudget.instances[-1].peak_frames, 4)
            self.assertTrue(any('png_decode_pool workers=4 window=4 peak_jobs=4' in call.args[1]
                                for call in log.call_args_list))

    def test_ordered_decode_overlaps_slow_processing_and_failure_releases_credits(self):
        class DecodeSequence(FakeSequence):
            release=threading.Event()
            second_decoded=threading.Event()
            decode_threads=[]
            process_threads=[]
            def __init__(self,setup,controller):
                super().__init__(setup,controller)
                self.setup=setup
                self.size=(setup['width'],setup['height'])
                self.reduced=self.size
            def decode_prepare(self, encoded):
                self.decode_threads.append(threading.get_ident())
                try:
                    return RealEnhancementSequence.decode_prepare(self,encoded)
                finally:
                    if len(self.decode_threads) == 2: self.second_decoded.set()
            def push_packed(self, pixels, index):
                self.process_threads.append(threading.get_ident())
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5): raise RuntimeError('test timeout')
                return self.png_output,False
        DecodeSequence.png_output=self.png
        class ObservedBudget(module._FrameBudget):
            instances=[]
            def __init__(self,*args):
                super().__init__(*args); self.instances.append(self)
        for malformed in (False,True):
            with self.subTest(malformed=malformed):
                FakeSequence.instances=[]; ObservedBudget.instances=[]
                DecodeSequence.release.clear(); DecodeSequence.second_decoded.clear()
                DecodeSequence.decode_threads=[]; DecodeSequence.process_threads=[]
                with patch.object(module,'EnhancementSequence',DecodeSequence), \
                     patch.object(module,'_FrameBudget',ObservedBudget):
                    try:
                        with self.connect() as socket:
                            socket.send_json(self.setup); socket.receive_json()
                            self.send_frame(socket,0)
                            self.assertTrue(DecodeSequence.instances[-1].entered.wait(2))
                            if malformed:
                                socket.send_json(dict(type='frame',index=1,bytes=3)); socket.send_bytes(b'bad')
                            else:
                                self.send_frame(socket,1)
                            self.assertTrue(DecodeSequence.second_decoded.wait(2))
                            self.assertNotEqual(DecodeSequence.decode_threads[0],DecodeSequence.process_threads[0])
                            self.assertLessEqual(len(set(DecodeSequence.decode_threads)),2)
                            DecodeSequence.release.set()
                            self.assertEqual(socket.receive_json()['type'],'enhanced')
                            socket.receive_bytes()
                            if malformed:
                                self.assertEqual(socket.receive_json()['type'],'error')
                            else:
                                self.assertEqual(socket.receive_json()['index'],1)
                                socket.receive_bytes()
                                socket.send_json(dict(type='end'))
                                self.assertEqual(socket.receive_json()['type'],'done')
                    finally:
                        DecodeSequence.release.set()
                    self.assertTrue(DecodeSequence.instances[-1].closed.wait(3))
                    self.assertEqual(ObservedBudget.instances[-1].frames,0)
                    self.assertLessEqual(ObservedBudget.instances[-1].peak_frames,2)

    def test_parallel_decode_finishes_out_of_order_but_emits_in_order(self):
        class ParallelDecode(FakeSequence):
            first_entered = threading.Event()
            second_done = threading.Event()
            release = threading.Event()
            lock = threading.Lock()
            calls = 0
            def decode_prepare(self, data):
                with self.lock:
                    type(self).calls += 1
                    call = type(self).calls
                if call == 1:
                    self.first_entered.set()
                    if not self.release.wait(5):
                        raise RuntimeError('test timeout')
                else:
                    self.second_done.set()
                return data
        class ObservedBudget(module._FrameBudget):
            instances = []
            def __init__(self, *args):
                super().__init__(*args)
                self.instances.append(self)
        with patch.object(module, 'EnhancementSequence', ParallelDecode), \
             patch.object(module, '_FrameBudget', ObservedBudget):
            try:
                with self.connect() as socket:
                    socket.send_json(self.setup); socket.receive_json()
                    self.send_frame(socket, 0)
                    self.assertTrue(ParallelDecode.first_entered.wait(2))
                    self.send_frame(socket, 1)
                    self.assertTrue(ParallelDecode.second_done.wait(2))
                    ParallelDecode.release.set()
                    for index in range(2):
                        self.assertEqual(socket.receive_json()['index'], index)
                        socket.receive_bytes()
                    socket.send_json(dict(type='end'))
                    self.assertEqual(socket.receive_json()['type'], 'done')
            finally:
                ParallelDecode.release.set()
            self.assertEqual(ObservedBudget.instances[-1].frames, 0)
    def test_ordered_packing_overlaps_blocked_native_processing(self):
        class PackSequence(FakeSequence):
            release=threading.Event(); second_packed=threading.Event()
            pack_threads=[]; process_threads=[]
            def pack_prepared(self,data,index):
                self.pack_threads.append(threading.get_ident())
                if index == 1: self.second_packed.set()
                return data
            def push_packed(self,data,index):
                self.process_threads.append(threading.get_ident())
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5): raise RuntimeError('test timeout')
                return self.push(data,index)
        FakeSequence.instances=[]; PackSequence.release.clear(); PackSequence.second_packed.clear()
        PackSequence.pack_threads=[]; PackSequence.process_threads=[]
        with patch.object(module,'EnhancementSequence',PackSequence):
            try:
                with self.connect() as socket:
                    socket.send_json(self.setup); socket.receive_json()
                    self.send_frame(socket,0)
                    self.assertTrue(PackSequence.instances[-1].entered.wait(2))
                    self.send_frame(socket,1)
                    self.assertTrue(PackSequence.second_packed.wait(2))
                    self.assertEqual(len(set(PackSequence.pack_threads)),1)
                    self.assertNotEqual(PackSequence.pack_threads[0],PackSequence.process_threads[0])
                    PackSequence.release.set()
                    for index in range(2):
                        self.assertEqual(socket.receive_json()['index'],index); socket.receive_bytes()
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
            finally: PackSequence.release.set()
        self.assertTrue(PackSequence.instances[-1].closed.wait(3))

    def test_vsr_open_process_close_share_owner_and_overlap_downstream(self):
        class OwnerSequence(FakeSequence):
            release=threading.Event(); second_vsr=threading.Event()
            owner_threads=[]; process_threads=[]
            def open_vsr(self): self.owner_threads.append(threading.get_ident())
            def run_vsr(self,data,index):
                self.owner_threads.append(threading.get_ident())
                if index == 1: self.second_vsr.set()
                return data
            def push_vsr(self,data,index):
                self.process_threads.append(threading.get_ident())
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5): raise RuntimeError('test timeout')
                return self.push(data,index)
            def close_vsr(self,**kwargs): self.owner_threads.append(threading.get_ident())
        FakeSequence.instances=[]; OwnerSequence.release.clear(); OwnerSequence.second_vsr.clear()
        OwnerSequence.owner_threads=[]; OwnerSequence.process_threads=[]
        with patch.object(module,'EnhancementSequence',OwnerSequence):
            try:
                with self.connect() as socket:
                    socket.send_json(dict(self.setup,target_width=192,target_height=144)); socket.receive_json()
                    self.send_frame(socket,0)
                    self.assertTrue(OwnerSequence.instances[-1].entered.wait(2))
                    self.send_frame(socket,1)
                    self.assertTrue(OwnerSequence.second_vsr.wait(2))
                    self.assertEqual(len(set(OwnerSequence.owner_threads)),1)
                    self.assertNotEqual(OwnerSequence.owner_threads[0],OwnerSequence.process_threads[0])
                    OwnerSequence.release.set()
                    for index in range(2):
                        self.assertEqual(socket.receive_json()['index'],index); socket.receive_bytes()
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
            finally: OwnerSequence.release.set()
        self.assertEqual(len(OwnerSequence.owner_threads),4)
        self.assertEqual(len(set(OwnerSequence.owner_threads)),1)

    def test_ordered_vsr_output_conversion_overlaps_downstream(self):
        class UnpackSequence(FakeSequence):
            release=threading.Event(); second_unpacked=threading.Event()
            unpack_threads=[]; process_threads=[]
            def unpack_vsr(self,data,index):
                self.unpack_threads.append(threading.get_ident())
                if index == 1: self.second_unpacked.set()
                return data
            def push_unpacked(self,data,index):
                self.process_threads.append(threading.get_ident())
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5): raise RuntimeError('test timeout')
                return self.push(data,index)
        FakeSequence.instances=[]; UnpackSequence.release.clear(); UnpackSequence.second_unpacked.clear()
        UnpackSequence.unpack_threads=[]; UnpackSequence.process_threads=[]
        with patch.object(module,'EnhancementSequence',UnpackSequence):
            try:
                with self.connect() as socket:
                    socket.send_json(dict(self.setup,target_width=192,target_height=144)); socket.receive_json()
                    self.send_frame(socket,0)
                    self.assertTrue(UnpackSequence.instances[-1].entered.wait(2))
                    self.send_frame(socket,1)
                    self.assertTrue(UnpackSequence.second_unpacked.wait(2))
                    self.assertEqual(len(set(UnpackSequence.unpack_threads)),1)
                    self.assertNotEqual(UnpackSequence.unpack_threads[0],UnpackSequence.process_threads[0])
                    UnpackSequence.release.set()
                    for index in range(2):
                        self.assertEqual(socket.receive_json()['index'],index); socket.receive_bytes()
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
            finally: UnpackSequence.release.set()
        self.assertTrue(UnpackSequence.instances[-1].closed.wait(3))

    def test_flow_stage_overlaps_ordered_neural_processing(self):
        class FlowSequence(FakeSequence):
            release = threading.Event()
            second_flow = threading.Event()
            flow_threads = []
            neural_threads = []
            def prepare_flow(self, data, index):
                self.flow_threads.append(threading.get_ident())
                if index == 1:
                    self.second_flow.set()
                return data
            def run_neural(self, data, index):
                self.neural_threads.append(threading.get_ident())
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5):
                        raise RuntimeError("test timeout")
                return data
        FlowSequence.release.clear(); FlowSequence.second_flow.clear()
        FlowSequence.flow_threads = []; FlowSequence.neural_threads = []
        with patch.object(module, 'EnhancementSequence', FlowSequence):
            try:
                with self.connect() as socket:
                    socket.send_json(self.setup); socket.receive_json()
                    self.send_frame(socket, 0)
                    self.assertTrue(FlowSequence.instances[-1].entered.wait(2))
                    self.send_frame(socket, 1)
                    self.assertTrue(FlowSequence.second_flow.wait(2))
                    self.assertNotEqual(FlowSequence.flow_threads[0], FlowSequence.neural_threads[0])
                    FlowSequence.release.set()
                    for index in range(2):
                        self.assertEqual(socket.receive_json()['index'], index); socket.receive_bytes()
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'], 'done')
            finally:
                FlowSequence.release.set()

    def test_neural_owner_affinity_overlap_and_worker_loss_code(self):
        class NeuralSequence(FakeSequence):
            release=threading.Event(); second_neural=threading.Event()
            owner_threads=[]; process_threads=[]; fail_second=False
            def open_neural(self): self.owner_threads.append(threading.get_ident())
            def run_neural(self,data,index):
                self.owner_threads.append(threading.get_ident())
                if index == 1:
                    self.second_neural.set()
                    if self.fail_second: raise module.WorkerLost('worker lost')
                return data
            def push_neural(self,data,index):
                self.process_threads.append(threading.get_ident())
                if index == 0:
                    self.entered.set()
                    if not self.release.wait(5): raise RuntimeError('test timeout')
                return self.push(data,index)
            def close_neural(self,**kwargs): self.owner_threads.append(threading.get_ident())
        for fail in (False,True):
            with self.subTest(worker_loss=fail):
                FakeSequence.instances=[]; NeuralSequence.release.clear(); NeuralSequence.second_neural.clear()
                NeuralSequence.owner_threads=[]; NeuralSequence.process_threads=[]; NeuralSequence.fail_second=fail
                with patch.object(module,'EnhancementSequence',NeuralSequence):
                    try:
                        with self.connect() as socket:
                            socket.send_json(self.setup); socket.receive_json(); self.send_frame(socket,0)
                            self.assertTrue(NeuralSequence.instances[-1].entered.wait(2))
                            self.send_frame(socket,1)
                            self.assertTrue(NeuralSequence.second_neural.wait(2))
                            self.assertEqual(len(set(NeuralSequence.owner_threads)),1)
                            self.assertNotEqual(NeuralSequence.owner_threads[0],NeuralSequence.process_threads[0])
                            NeuralSequence.release.set()
                            self.assertEqual(socket.receive_json()['index'],0); socket.receive_bytes()
                            if fail:
                                error=socket.receive_json()
                                self.assertEqual((error['type'],error['code']),('error',module.RECOVERY_CODE))
                            else:
                                self.assertEqual(socket.receive_json()['index'],1); socket.receive_bytes()
                                socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
                    finally: NeuralSequence.release.set()
                self.assertEqual(len(set(NeuralSequence.owner_threads)),1)
                self.assertTrue(NeuralSequence.instances[-1].closed.wait(3))

    def test_split_neural_socket_overlaps_stages_and_cleans_up(self):
        class SplitSequence(FakeSequence):
            prepared_second = threading.Event()
            evaluated = []
            finished = []
            stage_threads = {}
            def open_neural(self): self._split_neural = True
            def prepare_neural_split(self, data, index):
                self.stage_threads.setdefault('prepare', threading.get_ident())
                if index == 1: self.prepared_second.set()
                return data
            def evaluate_neural_split(self, data, index):
                self.stage_threads.setdefault('evaluate', threading.get_ident())
                if index == 0 and not self.prepared_second.wait(5):
                    raise RuntimeError('preparation did not overlap evaluation')
                self.evaluated.append(index)
                return data
            def finish_neural_split(self, data, index):
                self.stage_threads.setdefault('finish', threading.get_ident())
                self.finished.append(index)
                return data
        SplitSequence.prepared_second.clear()
        SplitSequence.evaluated = []
        SplitSequence.finished = []
        SplitSequence.stage_threads = {}
        sentinel = object()
        with patch.object(module, 'EnhancementSequence', SplitSequence), \
             patch.object(module, 'DLSSFrameSession', sentinel), \
             patch.object(module, 'RemoteFrameSession', sentinel):
            with self.connect() as socket:
                socket.send_json(self.setup); self.assertEqual(socket.receive_json()['type'], 'ready')
                self.send_frame(socket, 0); self.send_frame(socket, 1)
                for index in range(2):
                    self.assertEqual(socket.receive_json()['index'], index); socket.receive_bytes()
                socket.send_json(dict(type='end'))
                self.assertEqual(socket.receive_json()['type'], 'done')
        self.assertEqual(SplitSequence.evaluated, [0, 1])
        self.assertEqual(SplitSequence.finished, [0, 1])
        self.assertEqual(len(set(SplitSequence.stage_threads.values())), 3)
        self.assertTrue(SplitSequence.instances[-1].closed.wait(3))

    def test_short_and_long_streams_keep_admission_bounded(self):
        for count in (2,30):
            with self.subTest(count=count), patch.object(module.app_log,'info') as log:
                with self.connect() as socket:
                    socket.send_json(dict(self.setup,frame_count=count)); socket.receive_json()
                    for index in range(count):
                        self.send_frame(socket,index)
                        self.assertEqual(socket.receive_json()['index'],index)
                        socket.receive_bytes()
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
                lines=[call.args[1] for call in log.call_args_list]
                self.assertTrue(any('remaining_items=0 remaining_bytes=0' in line for line in lines))
                self.assertTrue(any('receive_peak ' in line and 'remaining=0' in line for line in lines))
                end=next(line for line in lines if 'end status=complete' in line)
                self.assertIn(f'received={count}/{count} processed={count} sent={count}/{count}',end)

    def test_ordered_encoder_worker_and_reusable_slot(self):
        for _ in range(2):
            with self.connect() as socket:
                socket.send_json(self.setup)
                self.assertEqual(socket.receive_json()['output_count'],2)
                for i in range(2):
                    self.send_frame(socket,i)
                    header=socket.receive_json()
                    self.assertEqual((header['type'],header['index']),('enhanced',i))
                    self.assertEqual(socket.receive_bytes(),self.png)
                socket.send_json(dict(type='end'))
                self.assertEqual(socket.receive_json()['type'],'done')
                self.assertTrue(FakeSequence.instances[-1].closed.is_set())
                threads=FakeSequence.instances[-1].threads
                self.assertEqual(threads[0],threads[-1])
                self.assertEqual(threads[1],threads[2])
                self.assertNotEqual(threads[0],threads[1])

    def test_disconnect_during_processing_releases_slot_after_worker_finishes(self):
        FakeSequence.block=True
        with self.connect() as socket:
            socket.send_json(self.setup); socket.receive_json(); self.send_frame(socket,0)
            self.assertTrue(FakeSequence.instances[-1].entered.wait(2))
        self.assertTrue(FakeSequence.instances[-1].closed.wait(3))
        FakeSequence.block=False
        with self.connect() as socket:
            socket.send_json(self.setup); self.assertEqual(socket.receive_json()['type'],'ready')

    def test_queued_client_disconnect_cannot_cancel_owner(self):
        with self.connect() as first:
            first.send_json(self.setup); first.receive_json()
            with self.connect() as second:
                second.send_json(dict(self.setup,queue_status=True))
                self.assertEqual(second.receive_json(),dict(type='queued',position=1))
                self.assertEqual(len(FakeSequence.instances),1)
            self.assertFalse(FakeSequence.instances[0].controller.cancel.is_set())

    def test_queued_client_starts_after_owner_completes(self):
        with self.connect() as first, self.connect() as second:
            first.send_json(self.setup); first.receive_json()
            second.send_json(dict(self.setup,queue_status=True))
            self.assertEqual(second.receive_json()['type'],'queued')
            for i in range(2):
                self.send_frame(first,i); first.receive_json(); first.receive_bytes()
            first.send_json(dict(type='end'))
            self.assertEqual(first.receive_json()['type'],'done')
            self.assertEqual(second.receive_json()['type'],'ready')
            self.assertTrue(FakeSequence.instances[0].closed.is_set())

    def test_invalid_order_and_renderer_failure_cleanup(self):
        for fail in (False,True):
            FakeSequence.fail=fail
            with self.connect() as socket:
                socket.send_json(self.setup); socket.receive_json()
                self.send_frame(socket,0 if fail else 9)
                self.assertEqual(socket.receive_json()['type'],'error')
                self.assertTrue(FakeSequence.instances[-1].closed.is_set())


if __name__=='__main__': unittest.main()
