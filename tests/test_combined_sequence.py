import asyncio
import io
import inspect
import threading
import unittest
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient

import test_temporal_sequence as temporal
from src.neural_rendering import sequence
from src.frame_interpolation import stream as interpolation
from src.core.jobs import JobController


class NativeInterpolation:
    instances = []
    def __init__(self, width, height, count, generated, controller):
        self.previous = None
        self.closed = False
        self.instances.append(self)
    def process_frame(self, rgba, motion, timestamp, *, reset):
        assert motion.shape == (*rgba.shape[:2], 2)
        frames = [] if reset else [np.rint((self.previous.astype(float)+rgba)/2).astype(np.uint8)]
        self.previous = rgba.copy()
        return frames
    def close(self): self.closed = True


class CombinedTests(unittest.TestCase):
    def setUp(self):
        temporal.ProcessingTests.setUp(self)
        NativeInterpolation.instances=[]
        for name,value in [('DirectDLSSGSession',NativeInterpolation),
                           ('probe_frame_interpolation_capabilities',lambda:SimpleNamespace(available=True))]:
            p=patch.object(interpolation,name,value); p.start(); self.addCleanup(p.stop)
        original=temporal.Neural.process
        def enhanced(session, **kwargs):
            rgba,pts=original(session,**kwargs)
            rgba[...,:3] = np.minimum(rgba[...,:3].astype(int)+10,255).astype(np.uint8)
            return rgba,pts
        p=patch.object(temporal.Neural,'process',enhanced); p.start(); self.addCleanup(p.stop)
        self.setup.update(version=2,target_width=128,target_height=96,
                          enable_frame_interpolation=True,interpolation_multiplier=2)

    def test_late_resize_streams_interpolated_frames(self):
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', sequence.enhancement_socket)])
        setup = dict(self.setup, target_width=64, target_height=64, frame_count=2,
                     downscale_after_merserk=True)
        with TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup)
            ready = socket.receive_json()
            self.assertEqual((ready['width'], ready['height'], ready['downscale_after_merserk']), (64, 64, True))
            for index in range(2):
                data = temporal.png((20 + index * 16,)*3 + (180,))
                socket.send_json(dict(type='frame', index=index, bytes=len(data)))
                socket.send_bytes(data)
                for output in range(1 if index == 0 else 2):
                    header = socket.receive_json()
                    self.assertEqual(header['type'], 'enhanced')
                    payload = bytearray()
                    while len(payload) < header['bytes']:
                        payload.extend(socket.receive_bytes())
                    with Image.open(io.BytesIO(payload)) as image:
                        self.assertEqual((image.size, image.mode), ((64, 64), 'RGBA'))
                self.assertEqual(socket.receive_json(), dict(type='frame_done', index=index))
            socket.send_json(dict(type='end'))
            self.assertEqual(socket.receive_json()['type'], 'done')
        self.assertEqual(temporal.VSR.instances, [])
        self.assertEqual((temporal.Neural.instances[-1].settings['input_width'],
                          temporal.Neural.instances[-1].settings['input_height']), (128, 96))

    def test_all_multipliers_use_enhanced_originals_and_keep_neural_evaluation_count(self):
        for multiplier in (2,3,4,8):
            stream=sequence.CombinedEnhancementSequence(sequence.validate_setup(dict(self.setup,interpolation_multiplier=multiplier)),JobController())
            stream.open()
            outputs=[]
            try:
                for i,color in enumerate((20,36,52)):
                    frames,cut=stream.push_frames(temporal.png((color,color,color,180)),i)
                    self.assertFalse(cut)
                    self.assertLessEqual(len(frames),multiplier)
                    outputs.extend(int(frame[0,0,0]) for frame in frames)
                    self.assertTrue(all(np.all(frame[...,3]==180) for frame in frames))
            finally: stream.close()
            positions=[Fraction(3,8),Fraction(5,8)] if multiplier==3 else [Fraction(i,multiplier) for i in range(1,multiplier)]
            expected=[30]
            for start in (30,46):
                expected.extend(start+int(16*f) for f in positions)
                expected.append(start+16)
            self.assertEqual(outputs,expected)
            self.assertEqual(stream.stats['neural_evaluations'],6)
            self.assertEqual(stream.stats['output_frames'],2*multiplier+1)
            self.assertTrue(all(session.closed for session in NativeInterpolation.instances))
            self.assertIsNone(stream.previous)

    def test_prepared_pipeline_matches_synchronous_outputs_for_cascades_and_cuts(self):
        inputs = [(20, 100), (36, 120), (240, 220), (240, 180)]
        for multiplier in (2, 3, 4, 8):
            results = []
            for split in (False, True):
                subject = sequence.CombinedEnhancementSequence(dict(self.setup, frame_count=len(inputs),
                    interpolation_multiplier=multiplier), JobController())
                subject.open()
                outputs = []
                try:
                    for i, (color, alpha) in enumerate(inputs):
                        value = subject.push_pixels(temporal.png((color, color, color, alpha)), i)
                        if split:
                            value = subject.prepare_interpolation(value, i)
                            frames, cut = subject.run_prepared_interpolation(value, i)
                        else:
                            frames, cut = subject.run_interpolation(value, i)
                        outputs.append((cut, [frame.copy() for frame in frames]))
                finally:
                    subject.close()
                results.append(outputs)
            for (left_cut, left), (right_cut, right) in zip(*results):
                self.assertEqual(left_cut, right_cut)
                self.assertEqual(len(left), len(right))
                for a, b in zip(left, right):
                    np.testing.assert_array_equal(a, b)

    def test_socket_prepares_next_guide_while_native_evaluation_waits(self):
        entered, next_prepared, release = threading.Event(), threading.Event(), threading.Event()
        original_native = NativeInterpolation.process_frame
        original_prepare = interpolation.InterpolationStream.prepare_motion_rgba
        def native(session, rgba, motion, timestamp, *, reset):
            if timestamp == 0:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("preparation did not overlap native evaluation")
            return original_native(session, rgba, motion, timestamp, reset=reset)
        def prepare(subject, rgba, index, *, force_reset=False):
            result = original_prepare(subject, rgba, index, force_reset=force_reset)
            if index == 1 and entered.is_set():
                next_prepared.set()
            return result
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', sequence.enhancement_socket)])
        with patch.object(NativeInterpolation, 'process_frame', native), patch.object(interpolation.InterpolationStream, 'prepare_motion_rgba', prepare):
            with TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                try:
                    socket.send_json(dict(self.setup, frame_count=2))
                    self.assertEqual(socket.receive_json()['type'], 'ready')
                    for index, color in enumerate((20, 36)):
                        data = temporal.png((color, color, color, 180))
                        socket.send_json(dict(type='frame', index=index, bytes=len(data)))
                        socket.send_bytes(data)
                    socket.send_json(dict(type='end'))
                    self.assertTrue(entered.wait(5))
                    self.assertTrue(next_prepared.wait(5))
                finally:
                    release.set()

    def test_motion_option_validation_and_fallback_metadata(self):
        with self.assertRaises(ValueError):
            sequence.validate_setup(dict(self.setup, gpu_interpolation_motion="yes"))
        from src.frame_interpolation import guides
        with patch.object(guides.cv2.ocl, 'haveOpenCL', return_value=False):
            subject = sequence.CombinedEnhancementSequence(dict(self.setup, gpu_interpolation_motion=True), JobController())
            subject.open()
            try:
                info = subject.interpolation_motion_info()
                self.assertEqual(info['interpolation_motion_backend'], 'opencv_cpu')
                self.assertIn('unavailable', info['interpolation_motion_fallback_reason'])
            finally:
                subject.close()
            self.assertEqual(subject.interpolation_motion_info(), info)

    def test_motion_info_reports_each_cascade_backend_combination(self):
        subject = interpolation.InterpolationStream(dict(width=64, height=64, frame_count=2, multiplier=4), JobController())
        def stage(backend, reason=None):
            return SimpleNamespace(guides=SimpleNamespace(motion_backend=backend, motion_fallback_reason=reason))
        for stages, expected in (
            ([stage('opencv_cpu', 'unavailable'), stage('opencv_cpu', 'unavailable')], 'opencv_cpu'),
            ([stage('opencv_opencl'), stage('opencv_opencl')], 'opencv_opencl'),
            ([stage('opencv_opencl'), stage('opencv_cpu', 'OpenCL failed')], 'opencv_mixed'),
        ):
            subject.stages = stages
            info = subject.motion_info()
            self.assertEqual(info['interpolation_motion_backend'], expected)
            if expected == 'opencv_mixed':
                self.assertEqual(info['interpolation_motion_fallback_reason'], 'OpenCL failed')
            if expected == 'opencv_opencl':
                self.assertNotIn('interpolation_motion_fallback_reason', info)

    def test_opencl_motion_uses_empty_output_and_falls_back_on_error(self):
        from src.frame_interpolation import guides
        empty = object()
        resized = SimpleNamespace(get=lambda: np.zeros((64, 64, 2), dtype=np.float32))
        device = SimpleNamespace(type=lambda: 4, name=lambda: 'Test GPU')
        ocl = SimpleNamespace(haveOpenCL=lambda: True, setUseOpenCL=lambda enabled: None,
                              useOpenCL=lambda: True, DEVICE_TYPE_GPU=4,
                              Device=SimpleNamespace(getDefault=lambda: device))
        flow = SimpleNamespace(setUseSpatialPropagation=lambda value: None, setFinestScale=lambda value: None,
                               getPatchSize=lambda: 8, getUseSpatialPropagation=lambda: True)
        calls = []
        def calculate(current, previous, output):
            calls.append(output)
            if output is empty:
                return object()
            return np.zeros((64, 64, 2), dtype=np.float32)
        flow.calc = calculate
        with patch.object(guides.cv2, 'ocl', ocl), patch.object(guides.cv2, 'UMat', return_value=empty), \
             patch.object(guides.cv2, 'DISOpticalFlow_create', return_value=flow), \
             patch.object(guides.cv2, 'resize', return_value=resized):
            guide = guides.DLSSGGuideGenerator(64, 64, gpu_motion=True)
            guide.previous = np.zeros((64, 64), dtype=np.uint8)
            self.assertEqual(guide.motion_backend, 'opencv_opencl')
            guide._calculate(guide.previous)
            self.assertIs(calls[-1], empty)
            flow.calc = lambda current, previous, output: (_ for _ in ()).throw(RuntimeError('OpenCL failed')) if output is empty else np.zeros((64, 64, 2), dtype=np.float32)
            guide._calculate(guide.previous)
            self.assertEqual(guide.motion_backend, 'opencv_cpu')
            self.assertIn('OpenCL failed', guide.motion_fallback_reason)

    def test_scene_cut_repeats_enhanced_endpoints_and_keeps_alpha(self):
        stream=sequence.CombinedEnhancementSequence(dict(self.setup,frame_count=2,interpolation_multiplier=3),JobController())
        stream.open()
        try:
            frames,_=stream.push_frames(temporal.png((10,10,10,100)),0)
            frames,cut=stream.push_frames(temporal.png((240,240,240,220)),1)
            self.assertTrue(cut)
            self.assertEqual([int(f[0,0,0]) for f in frames],[20,250,250])
            self.assertEqual([int(f[0,0,3]) for f in frames],[100,220,220])
        finally: stream.close()

    def test_single_frame_and_disabled_interpolation_create_no_dlssg_session(self):
        for options in (dict(frame_count=1),dict(enable_frame_interpolation=False)):
            setup=dict(self.setup,**options)
            stream=sequence.CombinedEnhancementSequence(setup,JobController())
            stream.open()
            try:
                for i in range(setup['frame_count']):
                    self.assertEqual(len(stream.push_frames(temporal.png((20,20,20,255)),i)[0]),1)
            finally: stream.close()
        self.assertFalse(NativeInterpolation.instances)

    def test_interpolation_initialization_failure_releases_neural_session(self):
        stream=sequence.CombinedEnhancementSequence(self.setup,JobController())
        with patch.object(interpolation,'probe_frame_interpolation_capabilities',return_value=SimpleNamespace(available=False,detail='disabled')):
            with self.assertRaises(RuntimeError): stream.open()
        stream.close(abort=True)
        self.assertTrue(temporal.Neural.instances[-1].closed)

    def test_invalid_protocol_and_multiplier_rejected(self):
        for override in (dict(version=1),dict(interpolation_multiplier=5),dict(enable_frame_interpolation='yes')):
            with self.assertRaises(ValueError): sequence.validate_setup(dict(self.setup,**override))

    def test_real_socket_contract_one_upload_and_multiple_ordered_downloads(self):
        app=Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',sequence.enhancement_socket)])
        with TestClient(app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(dict(self.setup,interpolation_multiplier=4))
            ready=socket.receive_json()
            self.assertEqual((ready['version'],ready['output_count']),(2,9))
            output_index=0
            for index,color in enumerate((20,36,52)):
                data=temporal.png((color,color,color,180))
                socket.send_json(dict(type='frame',index=index,bytes=len(data)))
                socket.send_bytes(data)
                for _ in range(1 if index==0 else 4):
                    header=socket.receive_json()
                    self.assertEqual((header['type'],header['index']),('enhanced',output_index))
                    data=bytearray()
                    while len(data)<header['bytes']: data.extend(socket.receive_bytes())
                    with Image.open(io.BytesIO(data)) as image:
                        self.assertEqual(image.mode,'RGBA')
                        self.assertEqual(image.getpixel((0,0))[3],180)
                    output_index+=1
                self.assertEqual(socket.receive_json(),dict(type='frame_done',index=index))
            socket.send_json(dict(type='end'))
            done=socket.receive_json()
            self.assertEqual(done['type'],'done')
            self.assertEqual(done['stats']['frames'],3)
            self.assertEqual(done['stats']['output_frames'],9)
            self.assertTrue(temporal.Neural.instances[-1].closed)
            self.assertTrue(all(s.closed for s in NativeInterpolation.instances))

    def test_opted_in_socket_reports_cpu_fallback_on_ready_and_done(self):
        from src.frame_interpolation import guides
        app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', sequence.enhancement_socket)])
        payload = temporal.png((20, 20, 20, 180))
        with patch.object(guides.cv2.ocl, 'haveOpenCL', return_value=False):
            with TestClient(app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(dict(self.setup, frame_count=2, gpu_interpolation_motion=True))
                ready = socket.receive_json()
                self.assertEqual(ready['interpolation_motion_backend'], 'opencv_cpu')
                self.assertIn('unavailable', ready['interpolation_motion_fallback_reason'])
                for index in range(2):
                    socket.send_json(dict(type='frame', index=index, bytes=len(payload)))
                    socket.send_bytes(payload)
                    for _ in range(1 if index == 0 else 2):
                        header = socket.receive_json()
                        if index == 0:
                            self.assertEqual(header['interpolation_motion_backend'], 'opencv_cpu')
                        received = bytearray()
                        while len(received) < header['bytes']:
                            received.extend(socket.receive_bytes())
                    acknowledgment = socket.receive_json()
                    self.assertEqual(acknowledgment['type'], 'frame_done')
                socket.send_json(dict(type='end'))
                done = socket.receive_json()
                self.assertEqual(done['interpolation_motion_backend'], 'opencv_cpu')
                self.assertEqual(done['interpolation_motion_fallback_reason'], ready['interpolation_motion_fallback_reason'])

    def test_v2_diagnostics_count_generated_frames_and_encode(self):
        app=Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',sequence.enhancement_socket)])
        setup=dict(self.setup,frame_count=2,interpolation_multiplier=2,frame_limit=0)
        payload=temporal.png((20,20,20,180))
        output_bytes=0
        wait_sites=[]
        original_record=sequence._SequenceTimings.record
        def record(timings,name,duration):
            if name == 'input_wait':
                wait_sites.append(any(frame.function == 'receive_one' for frame in inspect.stack()))
            return original_record(timings,name,duration)
        with patch.object(sequence.app_log,'info') as log, \
             patch.object(sequence._SequenceTimings,'record',new=record):
            with TestClient(app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(setup); ready=socket.receive_json()
                self.assertEqual((ready['output_count'], ready['frame_limit']),(3,0))
                output_index=0
                for index in range(2):
                    socket.send_json(dict(type='frame',index=index,bytes=len(payload)))
                    socket.send_bytes(payload)
                    for _ in range(1 if index==0 else 2):
                        header=socket.receive_json()
                        self.assertEqual(header['index'],output_index)
                        output_index+=1
                        data=bytearray()
                        while len(data)<header['bytes']: data.extend(socket.receive_bytes())
                        output_bytes+=len(data)
                    self.assertEqual(socket.receive_json(),dict(type='frame_done',index=index))
                socket.send_json(dict(type='end'))
                self.assertEqual(socket.receive_json()['type'],'done')
        lines=[call.args[1] for call in log.call_args_list]
        end=next(line for line in lines if 'end status=complete' in line)
        self.assertIn('received=2/2 processed=2 sent=3/3',end)
        self.assertIn(f'png_in_bytes={2*len(payload)}',end)
        self.assertIn(f'png_out_bytes={output_bytes}',end)
        stage=next(line for line in lines if 'png_encode=' in line)
        self.assertRegex(stage, r'png_encode=[0-9.]+/3/[0-9.]+')
        self.assertRegex(stage, r'output_send=[0-9.]+/3/[0-9.]+')
        waits=next(line for line in lines if 'input_wait=' in line)
        self.assertRegex(waits, r'input_wait=[0-9.]+/2/[0-9.]+')
        self.assertEqual(wait_sites,[True,True])
        self.assertTrue(any('input_prepare=' in line for line in lines))
        self.assertTrue(all(len(line)<300 for line in lines))

    def test_interpolation_owner_affinity_and_overlap_with_encoding(self):
        class TrackedInterpolation(NativeInterpolation):
            owners=[]; second=threading.Event(); calls=0
            def __init__(self,*args,**kwargs):
                self.owners.append(threading.get_ident())
                super().__init__(*args,**kwargs)
            def process_frame(self,*args,**kwargs):
                self.owners.append(threading.get_ident())
                type(self).calls+=1
                if self.calls == 2: self.second.set()
                return super().process_frame(*args,**kwargs)
            def close(self):
                self.owners.append(threading.get_ident())
                super().close()
        TrackedInterpolation.owners=[]; TrackedInterpolation.calls=0; TrackedInterpolation.second.clear()
        entered=threading.Event(); release=threading.Event(); encoder_threads=[]
        original_encode=sequence.encode_frame
        def slow_encode(*args):
            encoder_threads.append(threading.get_ident())
            if len(encoder_threads)==1:
                entered.set()
                if not release.wait(5): raise RuntimeError('test timeout')
            return original_encode(*args)
        app=Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',sequence.enhancement_socket)])
        with patch.object(interpolation,'DirectDLSSGSession',TrackedInterpolation), \
             patch.object(sequence,'encode_frame',side_effect=slow_encode):
            try:
                with TestClient(app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                    socket.send_json(dict(self.setup,frame_count=2)); socket.receive_json()
                    data=temporal.png((20,20,20,180))
                    socket.send_json(dict(type='frame',index=0,bytes=len(data))); socket.send_bytes(data)
                    self.assertTrue(entered.wait(2))
                    socket.send_json(dict(type='frame',index=1,bytes=len(data))); socket.send_bytes(data)
                    self.assertTrue(TrackedInterpolation.second.wait(2))
                    self.assertNotEqual(TrackedInterpolation.owners[0],encoder_threads[0])
                    release.set()
                    for index in range(2):
                        for _ in range(1 if index==0 else 2):
                            header=socket.receive_json(); received=bytearray()
                            while len(received)<header['bytes']: received.extend(socket.receive_bytes())
                        self.assertEqual(socket.receive_json(),dict(type='frame_done',index=index))
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
            finally: release.set()
        self.assertEqual(len(TrackedInterpolation.owners),4)
        self.assertEqual(len(set(TrackedInterpolation.owners)),1)

    def test_encoding_emits_first_frame_before_whole_interval_is_encoded(self):
        entered=threading.Event(); release=threading.Event(); calls=[]
        original_encode=sequence.encode_frame
        def slow_encode(*args):
            calls.append(threading.get_ident())
            if len(calls)==3:
                entered.set()
                if not release.wait(5): raise RuntimeError('test timeout')
            return original_encode(*args)
        app=Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',sequence.enhancement_socket)])
        with patch.object(sequence,'encode_frame',side_effect=slow_encode):
            try:
                with TestClient(app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                    socket.send_json(dict(self.setup,frame_count=2)); socket.receive_json()
                    data=temporal.png((20,20,20,180))
                    socket.send_json(dict(type='frame',index=0,bytes=len(data))); socket.send_bytes(data)
                    header=socket.receive_json(); socket.receive_bytes()
                    self.assertEqual(header['index'],0)
                    self.assertEqual(socket.receive_json(),dict(type='frame_done',index=0))
                    socket.send_json(dict(type='frame',index=1,bytes=len(data))); socket.send_bytes(data)
                    self.assertTrue(entered.wait(2))
                    header=socket.receive_json(); socket.receive_bytes()
                    self.assertEqual(header['index'],1)
                    release.set()
                    header=socket.receive_json(); socket.receive_bytes()
                    self.assertEqual(header['index'],2)
                    self.assertEqual(socket.receive_json(),dict(type='frame_done',index=1))
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
            finally: release.set()
        self.assertEqual(len(set(calls)),1)

    def test_feature_matrix_preserves_v1_v2_order_and_alpha(self):
        app=Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',sequence.enhancement_socket)])
        for vsr in (False,True):
            for neural in (False,True):
                for interpolate in (False,True):
                    for version in ((2,) if interpolate else (1,2)):
                        with self.subTest(vsr=vsr,neural=neural,interpolate=interpolate,version=version):
                            options=dict(self.setup,version=version,frame_count=2,
                                target_width=192 if vsr else 128,target_height=144 if vsr else 96,
                                enable_neural_rendering=neural,parameters={'nr_passes':2} if neural else {},
                                enable_frame_interpolation=interpolate,interpolation_multiplier=2)
                            with TestClient(app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                                socket.send_json(options); ready=socket.receive_json()
                                self.assertEqual(ready['output_count'],3 if interpolate else 2)
                                output_index=0
                                for index in range(2):
                                    payload=temporal.png((20+index*16,)*3+(180,))
                                    socket.send_json(dict(type='frame',index=index,bytes=len(payload))); socket.send_bytes(payload)
                                    for _ in range(1 if index==0 or not interpolate else 2):
                                        header=socket.receive_json(); self.assertEqual(header['index'],output_index)
                                        data=bytearray()
                                        while len(data)<header['bytes']: data.extend(socket.receive_bytes())
                                        with Image.open(io.BytesIO(data)) as image:
                                            self.assertEqual(image.getpixel((0,0))[3],180)
                                            self.assertEqual(image.size,(options['target_width'],options['target_height']))
                                        output_index+=1
                                    if version == 2: self.assertEqual(socket.receive_json(),dict(type='frame_done',index=index))
                                socket.send_json(dict(type='end')); done=socket.receive_json()
                                self.assertEqual(done['type'],'done')
                                self.assertEqual(done['stats']['frames'],2)
                                self.assertEqual(done['stats']['vsr_frames'],2 if vsr else 0)
                                if neural: self.assertEqual(done['stats']['neural_evaluations'],4)
                                if version == 2: self.assertEqual(done['stats']['output_frames'],3 if interpolate else 2)

    def test_slow_sender_8x_saturates_bounded_queue_and_reports_real_peaks(self):
        entered=threading.Event(); release=threading.Event(); encoder_ahead=threading.Event()
        original_send=sequence.WebSocket.send_bytes
        original_encode=sequence.encode_frame
        counts={'sent':0,'encoded':0}
        async def slow_send(socket,data):
            counts['sent']+=1
            if counts['sent']==1:
                entered.set()
                if not await asyncio.to_thread(release.wait,5): raise RuntimeError('test timeout')
            return await original_send(socket,data)
        def encode(*args):
            counts['encoded']+=1
            if counts['encoded']>=3: encoder_ahead.set()
            return original_encode(*args)
        app=Starlette(routes=[WebSocketRoute('/vts/enhance_sequence',sequence.enhancement_socket)])
        with patch.object(sequence.WebSocket,'send_bytes',slow_send), \
             patch.object(sequence,'encode_frame',side_effect=encode), patch.object(sequence.app_log,'info') as log:
            try:
                with TestClient(app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                    socket.send_json(dict(self.setup,frame_count=2,interpolation_multiplier=8,frame_limit=2)); socket.receive_json()
                    data=temporal.png((20,20,20,180))
                    socket.send_json(dict(type='frame',index=0,bytes=len(data))); socket.send_bytes(data)
                    self.assertTrue(entered.wait(2))
                    socket.send_json(dict(type='frame',index=1,bytes=len(data))); socket.send_bytes(data)
                    self.assertTrue(encoder_ahead.wait(5))
                    release.set()
                    output_index=0
                    for index in range(2):
                        for _ in range(1 if index==0 else 8):
                            header=socket.receive_json(); self.assertEqual(header['index'],output_index)
                            payload=bytearray()
                            while len(payload)<header['bytes']: payload.extend(socket.receive_bytes())
                            output_index+=1
                        self.assertEqual(socket.receive_json(),dict(type='frame_done',index=index))
                    socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
            finally: release.set()
        lines=[call.args[1] for call in log.call_args_list]
        peak=next(line for line in lines if 'queue_peak ' in line)
        self.assertIn('remaining_items=0 remaining_bytes=0',peak)
        encoded=next(line for line in lines if 'queue=encode ' in line)
        self.assertIn('peak_items=1',encoded)
        self.assertRegex(encoded,r'peak_logical_bytes=[1-9][0-9]*')
        self.assertIn('put_wait_s=',encoded); self.assertIn('get_wait_s=',encoded)
        reservation=next(line for line in lines if 'receive_peak ' in line)
        self.assertIn('frames=2 frame_limit=2',reservation); self.assertIn('remaining=0',reservation)
        self.assertTrue(all(len(line)<300 for line in lines))

    def test_combined_rgb_output_has_no_added_alpha_channel(self):
        stream=sequence.CombinedEnhancementSequence(dict(self.setup,channels=3,frame_count=2),JobController())
        stream.open()
        try:
            for i in range(2):
                frames,_=stream.push_frames(temporal.png((20+i,20+i,20+i),mode='RGB'),i)
                for frame in frames:
                    with Image.open(io.BytesIO(sequence.encode_frame(frame,3))) as image:
                        self.assertEqual(image.mode,'RGB')
        finally: stream.close()


if __name__=='__main__': unittest.main()
