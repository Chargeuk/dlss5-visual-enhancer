import asyncio
import io
import gc
import os
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient

import test_temporal_sequence as temporal
from test_combined_sequence import NativeInterpolation
from src.frame_interpolation import stream as interpolation
from src.neural_rendering import direct_output, sequence


class DirectSequenceTests(unittest.TestCase):
    def setUp(self):
        temporal.ProcessingTests.setUp(self)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'allowed'
        self.root.mkdir()
        roots = Path(self.temp.name) / 'roots.txt'
        roots.write_text(str(self.root), encoding='utf-8')
        patcher = patch.object(direct_output, 'DIRECT_ROOTS_PATH', roots)
        patcher.start(); self.addCleanup(patcher.stop)
        for name, value in [('DirectDLSSGSession', NativeInterpolation),
                            ('probe_frame_interpolation_capabilities', lambda: SimpleNamespace(available=True))]:
            patcher = patch.object(interpolation, name, value)
            patcher.start(); self.addCleanup(patcher.stop)
        self.app = Starlette(routes=[WebSocketRoute('/vts/enhance_sequence', sequence.enhancement_socket)])
        self.token_number = 0

    def stage(self):
        self.token_number += 1
        token = f'{self.token_number:032x}'
        stage = self.root / ('vts-direct-' + token)
        stage.mkdir()
        (stage / '.vts-probe').write_bytes(token.encode('ascii'))
        return stage, token

    def setup_direct(self, stage, token, **overrides):
        direct = dict(directory=str(stage), probe=token, prefix='mapped_list_000001', start_sequence=7,
                      format='png', quality=95, compression_level=3, tail_indices=[0, 2])
        direct.update(overrides)
        return dict(version=3, width=128, height=96, target_width=128, target_height=96,
                    frame_count=2, channels=4, enable_neural_rendering=False, parameters={},
                    enable_frame_interpolation=True, interpolation_multiplier=2, direct_output=direct)

    @staticmethod
    def frame(socket, index, color):
        payload = temporal.png((color, color, color, 180))
        socket.send_json(dict(type='frame', index=index, bytes=len(payload)))
        socket.send_bytes(payload)

    def test_late_resize_direct_jpeg_interpolated_output(self):
        stage, token = self.stage()
        setup = self.setup_direct(stage, token, format='jpg', tail_indices=[0, 2])
        setup.update(target_width=64, target_height=64, downscale_after_merserk=True)
        with TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup)
            self.assertEqual(socket.receive_json()['type'], 'direct_ready')
            socket.send_json(dict(type='direct_confirm'))
            ready = socket.receive_json()
            self.assertEqual((ready['width'], ready['height'], ready['downscale_after_merserk']), (64, 64, True))
            for index in range(2):
                self.frame(socket, index, 20 + 16 * index)
                self.assertEqual(socket.receive_json(), dict(type='frame_done', index=index, written=1 if index == 0 else 3))
            socket.send_json(dict(type='end'))
            self.assertEqual(socket.receive_json()['direct_output']['width'], 64)
        for output in range(7, 10):
            with Image.open(stage / f'mapped_list_000001_{output:06d}.jpg') as image:
                self.assertEqual((image.size, image.mode), ((64, 64), 'RGB'))
        with Image.open(stage / '.vts-context-000002.png') as image:
            self.assertEqual((image.size, image.mode), ((64, 64), 'RGBA'))
        self.assertEqual(temporal.VSR.instances, [])

    def test_v3_formats_handshake_files_tails_and_acknowledgements(self):
        for fmt, quality in [('png',95),('jpg',65),('webp',80),('webp',101)]:
            with self.subTest(format=fmt, quality=quality):
                stage, token = self.stage()
                setup = self.setup_direct(stage, token, format=fmt, quality=quality)
                setup['frame_limit'] = 0
                setup['upload_chunk_bytes'] = 512 * 1024
                saved=[]
                original_save=Image.Image.save
                def save(image, target, *args, **kwargs):
                    requested=kwargs.get('format')
                    if (requested == {'jpg':'JPEG','png':'PNG','webp':'WEBP'}[fmt]
                            and (fmt != 'png' or kwargs.get('compress_level') == 3)):
                        saved.append(dict(kwargs))
                    return original_save(image,target,*args,**kwargs)
                with patch.object(Image.Image,'save',new=save), TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                    socket.send_json(setup)
                    self.assertEqual(socket.receive_json(), dict(type='direct_ready', version=3))
                    self.assertEqual((stage / '.vts-reply').read_bytes(), token.encode('ascii'))
                    socket.send_json(dict(type='direct_confirm'))
                    ready = socket.receive_json()
                    self.assertEqual((ready['type'],ready['version'],ready['direct_output'],ready['channels']),
                                     ('ready',3,True,4))
                    self.assertEqual(ready['frame_limit'], 0)
                    self.assertEqual(ready['upload_chunk_bytes'], 512 * 1024)
                    self.frame(socket,0,20)
                    self.assertEqual(socket.receive_json(),dict(type='frame_done',index=0,written=1))
                    self.assertTrue((stage / f'mapped_list_000001_000007.{fmt}').is_file())
                    self.assertTrue((stage / '.vts-context-000000.png').is_file())
                    self.frame(socket,1,36)
                    self.assertEqual(socket.receive_json(),dict(type='frame_done',index=1,written=3))
                    self.assertTrue((stage / f'mapped_list_000001_000009.{fmt}').is_file())
                    self.assertTrue((stage / '.vts-context-000002.png').is_file())
                    socket.send_json(dict(type='end'))
                    done = socket.receive_json()
                    self.assertEqual(done['type'],'done')
                    self.assertEqual(done['direct_output'],dict(count=3,width=128,height=96,
                                                                 channels=3 if fmt == 'jpg' else 4))
                with Image.open(stage / '.vts-context-000002.png') as image:
                    self.assertEqual(image.mode,'RGBA')
                    self.assertEqual(image.getpixel((0,0)),(36,36,36,180))
                with Image.open(stage / f'mapped_list_000001_000007.{fmt}') as image:
                    self.assertEqual(image.mode,'RGB' if fmt == 'jpg' else 'RGBA')
                self.assertEqual(len(list(stage.glob(f'mapped_list_000001_*.{fmt}'))),3)
                self.assertEqual(len(saved),3)
                if fmt == 'png':
                    self.assertTrue(all(item['compress_level']==3 and item['optimize'] for item in saved))
                elif fmt == 'jpg':
                    self.assertTrue(all(item['quality']==quality and item['optimize'] for item in saved))
                else:
                    self.assertTrue(all(item['lossless']==(quality==101) and item['method']==3 and
                                        item['quality']==(100 if quality==101 else quality) for item in saved))
                self.assertFalse((stage / '.vts-context-000001.png').exists())

    def test_done_is_sent_with_only_protocol_files_even_if_tempfile_is_named(self):
        stage,token=self.stage()
        setup=self.setup_direct(stage,token,tail_indices=[0])
        setup.update(frame_count=1,enable_frame_interpolation=False)
        original_send=sequence.WebSocket.send_json
        named_tempfile=tempfile.NamedTemporaryFile
        sets_at_done=[]
        def named_journal(*args,**kwargs):
            return named_tempfile(*args,**kwargs,delete=True)
        async def observe_send(socket,message):
            if message.get('type') == 'done':
                sets_at_done.append({entry.name for entry in stage.iterdir()})
            return await original_send(socket,message)
        with patch.object(direct_output.tempfile,'TemporaryFile',side_effect=named_journal), \
             patch.object(sequence.WebSocket,'send_json',new=observe_send):
            with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(setup); self.assertEqual(socket.receive_json()['type'],'direct_ready')
                socket.send_json(dict(type='direct_confirm')); self.assertEqual(socket.receive_json()['type'],'ready')
                self.frame(socket,0,20)
                self.assertEqual(socket.receive_json(),dict(type='frame_done',index=0,written=1))
                socket.send_json(dict(type='end')); self.assertEqual(socket.receive_json()['type'],'done')
        self.assertEqual(sets_at_done,[{'.vts-probe','.vts-reply',
            '.vts-context-000000.png','mapped_list_000001_000007.png'}])

    def test_disabled_interpolation_uses_v3_acknowledgements(self):
        stage,token=self.stage()
        setup=self.setup_direct(stage,token,tail_indices=[1])
        setup['enable_frame_interpolation']=False
        with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup); self.assertEqual(socket.receive_json()['type'],'direct_ready')
            socket.send_json(dict(type='direct_confirm')); self.assertEqual(socket.receive_json()['output_count'],2)
            for i in range(2):
                self.frame(socket,i,20+i)
                self.assertEqual(socket.receive_json(),dict(type='frame_done',index=i,written=i+1))
            socket.send_json(dict(type='end'))
            self.assertEqual(socket.receive_json()['direct_output']['count'],2)
        self.assertTrue((stage / '.vts-context-000001.png').exists())

    def test_rejects_unsafe_settings_before_queue_or_native_work(self):
        bad_values = [dict(prefix='../x'),dict(prefix='x:stream'),dict(prefix='x.'),
                      dict(tail_indices=[2,1]),dict(tail_indices=[0,0]),dict(tail_indices=[3]),
                      dict(tail_indices=list(range(57))),dict(quality=0),dict(compression_level=10)]
        for override in bad_values:
            with self.subTest(override=override):
                stage,token=self.stage()
                with patch.object(sequence,'queued_socket_job',side_effect=AssertionError('queued too early')):
                    with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                        socket.send_json(self.setup_direct(stage,token,**override))
                        self.assertEqual(socket.receive_json()['type'],'error')
                self.assertEqual([p.name for p in stage.iterdir()],['.vts-probe'])

    def test_roots_marker_freshness_and_confirmation_fail_closed(self):
        cases=('no_root','outside','oversize_probe','reply','payload','bad_confirm')
        for case in cases:
            with self.subTest(case=case):
                stage,token=self.stage()
                if case=='no_root': direct_output.DIRECT_ROOTS_PATH.write_text('',encoding='utf-8')
                if case=='outside':
                    external=Path(self.temp.name)/('vts-direct-'+token)
                    external.mkdir(); (external/'.vts-probe').write_text(token,encoding='ascii')
                    stage=external
                if case=='oversize_probe': (stage/'.vts-probe').write_bytes(token.encode()+b'x')
                if case=='reply': (stage/'.vts-reply').write_text('unowned')
                if case=='payload': (stage/'unrelated').write_text('unowned')
                with patch.object(sequence,'queued_socket_job',side_effect=AssertionError('queued too early')):
                    with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                        socket.send_json(self.setup_direct(stage,token))
                        first=socket.receive_json()
                        if case=='bad_confirm':
                            self.assertEqual(first,dict(type='direct_ready',version=3))
                            (stage/'unrelated').write_text('unowned')
                            socket.send_json(dict(type='direct_confirm',extra=True))
                            self.assertEqual(socket.receive_json()['type'],'error')
                        else:
                            self.assertEqual(first['type'],'error')
                self.assertTrue((stage/'.vts-probe').exists())
                if case in ('reply','payload','bad_confirm'):
                    name='.vts-reply' if case=='reply' else 'unrelated'
                    self.assertEqual((stage/name).read_text(),'unowned')
                if case=='bad_confirm': self.assertFalse((stage/'.vts-reply').exists())
                if case=='no_root': direct_output.DIRECT_ROOTS_PATH.write_text(str(self.root),encoding='utf-8')

    def test_confirmation_wait_is_bounded_to_five_seconds(self):
        stage,token=self.stage()
        seen=[]
        original_wait=asyncio.wait_for
        async def wait_for(awaitable,timeout):
            seen.append(timeout)
            return await original_wait(awaitable,timeout)
        with patch.object(sequence.asyncio,'wait_for',new=wait_for):
            with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(self.setup_direct(stage,token)); socket.receive_json()
                socket.send_json(dict(type='direct_confirm',extra=True))
                self.assertEqual(socket.receive_json()['type'],'error')
        self.assertIn(5,seen)
        self.assertFalse((stage/'.vts-reply').exists())

    def test_journal_is_bounded_in_memory_and_cannot_authorize_unowned_cleanup(self):
        stage,token=self.stage()
        writer=direct_output.DirectOutput(self.setup_direct(stage,token)['direct_output'],3,4,None)
        unrelated=stage/'unrelated'; unrelated.write_text('keep')
        info=unrelated.stat()
        # A forged journal record cannot authorize deleting another file.
        writer.journal.write(__import__('json').dumps(['unrelated',info.st_dev,info.st_ino])+'\t'+'0'*32+'\n')
        self.assertFalse(hasattr(writer,'created'))
        writer.close(success=False)
        self.assertEqual(unrelated.read_text(),'keep')
        self.assertFalse((stage/'.vts-reply').exists())

    def test_journal_io_failure_still_releases_all_directory_handles(self):
        class BrokenJournal:
            def flush(self): raise OSError('disk full')
            def close(self): raise OSError('close failed')
        closed=[]
        def closer(handle):
            closed.append(handle)
            if handle == 2: raise OSError('close failed')
        writer=object.__new__(direct_output.DirectOutput)
        writer.journal=BrokenJournal()
        writer.handles=[(closer,1),(closer,2)]
        writer.close(success=False)
        self.assertEqual(closed,[2,1])
        self.assertEqual(writer.handles,[])
        self.assertIsNone(writer.journal)

    def test_failure_and_disconnect_remove_only_created_files(self):
        for disconnect in (False,True):
            with self.subTest(disconnect=disconnect):
                stage,token=self.stage()
                with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                    socket.send_json(self.setup_direct(stage,token)); socket.receive_json()
                    socket.send_json(dict(type='direct_confirm')); socket.receive_json()
                    self.frame(socket,0,20)
                    self.assertEqual(socket.receive_json(),dict(type='frame_done',index=0,written=1))
                    (stage/'unrelated').write_text('keep')
                    if not disconnect:
                        socket.send_json(dict(type='frame',index=1,bytes=3)); socket.send_bytes(b'bad')
                        self.assertEqual(socket.receive_json()['type'],'error')
                self.assertEqual({p.name for p in stage.iterdir()},{'.vts-probe','unrelated'})
                self.assertEqual((stage/'unrelated').read_text(),'keep')

    def test_partial_write_failure_removes_only_owned_files(self):
        stage,token=self.stage()
        original_create=direct_output.DirectOutput._create
        def fail_on_second(writer,filename):
            if filename == 'mapped_list_000001_000008.png':
                raise OSError('synthetic disk failure')
            return original_create(writer,filename)
        with patch.object(direct_output.DirectOutput,'_create',new=fail_on_second):
            with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(self.setup_direct(stage,token)); socket.receive_json()
                socket.send_json(dict(type='direct_confirm')); socket.receive_json()
                self.frame(socket,0,20)
                self.assertEqual(socket.receive_json(),dict(type='frame_done',index=0,written=1))
                (stage/'unrelated').write_text('keep')
                self.frame(socket,1,36)
                self.assertEqual(socket.receive_json()['type'],'error')
        self.assertEqual({p.name for p in stage.iterdir()},{'.vts-probe','unrelated'})
        self.assertEqual((stage/'unrelated').read_text(),'keep')

    def test_directory_or_probe_symlink_is_rejected(self):
        stage,token=self.stage()
        marker=stage/'.vts-probe'; marker.unlink()
        target=Path(self.temp.name)/'marker'; target.write_text(token,encoding='ascii')
        try:
            os.symlink(target,marker)
        except (OSError,NotImplementedError):
            self.skipTest('Creating a symlink is unavailable')
        with patch.object(sequence,'queued_socket_job',side_effect=AssertionError('queued too early')):
            with TestClient(self.app) as client,client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(self.setup_direct(stage,token))
                self.assertEqual(socket.receive_json()['type'],'error')
        self.assertEqual(target.read_text(),token)
        self.assertFalse((stage/'.vts-reply').exists())


    def test_jpeg_pool_writes_out_of_order_but_acknowledges_in_order(self):
        for multiplier in (1, 2):
            with self.subTest(multiplier=multiplier):
                stage, token = self.stage()
                setup = self.setup_direct(stage, token, format='jpg', tail_indices=[])
                setup.update(frame_count=8, frame_limit=0,
                             enable_frame_interpolation=multiplier == 2)
                gate, later_written = threading.Event(), threading.Event()
                prepared, written = [], []
                original_prepare = direct_output.DirectOutput.prepare_jpeg
                original_write = direct_output.DirectOutput.write_prepared
                def prepare(writer, index, rgba):
                    prepared.append(index)
                    if index == 0 and not gate.wait(10):
                        raise RuntimeError('timed out waiting for test gate')
                    return original_prepare(writer, index, rgba)
                def write(writer, files):
                    result = original_write(writer, files)
                    written.append(files[0][0])
                    if files[0][0].endswith('_000008.jpg'):
                        later_written.set()
                    return result
                try:
                    with patch.object(direct_output.DirectOutput, 'prepare_jpeg', new=prepare), \
                         patch.object(direct_output.DirectOutput, 'write_prepared', new=write), \
                         TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                        socket.send_json(setup); socket.receive_json()
                        socket.send_json(dict(type='direct_confirm')); socket.receive_json()
                        for i in range(8):
                            self.frame(socket, i, 20 + i * 10)
                        socket.send_json(dict(type='end'))
                        self.assertTrue(later_written.wait(5))
                        # Even with unlimited source credits, the stalled first job
                        # holds the whole fixed output window, including ready results.
                        time.sleep(.2)
                        self.assertLessEqual(len(prepared), sequence._DIRECT_JPEG_WINDOW)
                        self.assertNotIn('mapped_list_000001_000007.jpg', written)
                        gate.set()
                        acknowledgements = [socket.receive_json() for _ in range(8)]
                        self.assertEqual(acknowledgements, [dict(type='frame_done', index=i,
                            written=1 if i == 0 else i * multiplier + 1) for i in range(8)])
                        self.assertEqual(socket.receive_json()['type'], 'done')
                finally:
                    gate.set()
                self.assertEqual(len(written), 7 * multiplier + 1)
                for i in range(8):
                    with Image.open(stage / f'mapped_list_000001_{7 + i * multiplier:06d}.jpg') as image:
                        self.assertAlmostEqual(image.getpixel((0, 0))[0], ((20 + i * 10) * 180 + 255 * 75) / 255, delta=2)

    def test_jpeg_pool_failure_cleans_created_files(self):
        stage, token = self.stage()
        setup = self.setup_direct(stage, token, format='jpg', tail_indices=[])
        setup.update(frame_count=2, enable_frame_interpolation=False)
        original = direct_output.DirectOutput.write_prepared
        def fail(writer, files):
            if files[0][0].endswith('_000008.jpg'):
                raise OSError('synthetic JPEG write failure')
            return original(writer, files)
        with patch.object(direct_output.DirectOutput, 'write_prepared', new=fail), \
             TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup); socket.receive_json()
            socket.send_json(dict(type='direct_confirm')); socket.receive_json()
            self.frame(socket, 0, 20)
            self.assertEqual(socket.receive_json()['type'], 'frame_done')
            self.frame(socket, 1, 30)
            self.assertEqual(socket.receive_json()['type'], 'error')
        self.assertEqual({p.name for p in stage.iterdir()}, {'.vts-probe'})

    def test_jpeg_pool_disconnect_waits_for_active_preparation_and_cleans_up(self):
        stage, token = self.stage()
        setup = self.setup_direct(stage, token, format='jpg', tail_indices=[])
        setup.update(frame_count=2, enable_frame_interpolation=False)
        entered, gate, finished = threading.Event(), threading.Event(), threading.Event()
        original = direct_output.DirectOutput.prepare_jpeg
        def prepare(writer, index, rgba):
            entered.set()
            if not gate.wait(10):
                raise RuntimeError('timed out waiting for test gate')
            try:
                return original(writer, index, rgba)
            finally:
                finished.set()
        timer = threading.Timer(.3, gate.set)
        try:
            with patch.object(direct_output.DirectOutput, 'prepare_jpeg', new=prepare), \
                 TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
                socket.send_json(setup); socket.receive_json()
                socket.send_json(dict(type='direct_confirm')); socket.receive_json()
                self.frame(socket, 0, 20)
                self.assertTrue(entered.wait(5))
                timer.start()
            self.assertTrue(finished.is_set())
        finally:
            gate.set()
            if timer.is_alive():
                timer.join()
        self.assertEqual({p.name for p in stage.iterdir()}, {'.vts-probe'})

    def test_jpeg_pool_releases_written_artifacts_before_waiting_for_next_frame(self):
        stage, token = self.stage()
        setup = self.setup_direct(stage, token, format='jpg', tail_indices=[])
        setup.update(frame_count=2, enable_frame_interpolation=False)
        original = direct_output.DirectOutput.prepare_jpeg
        references = []
        class Artifacts:
            def __init__(self, files):
                self.files = files
            def __iter__(self):
                return iter(self.files)
        def prepare(writer, index, rgba):
            artifacts = Artifacts(original(writer, index, rgba))
            references.append(weakref.ref(artifacts))
            return artifacts
        with patch.object(direct_output.DirectOutput, 'prepare_jpeg', new=prepare), \
             TestClient(self.app) as client, client.websocket_connect('/vts/enhance_sequence') as socket:
            socket.send_json(setup); socket.receive_json()
            socket.send_json(dict(type='direct_confirm')); socket.receive_json()
            self.frame(socket, 0, 20)
            self.assertEqual(socket.receive_json()['type'], 'frame_done')
            gc.collect()
            self.assertIsNone(references[0]())
            self.frame(socket, 1, 30)
            self.assertEqual(socket.receive_json()['type'], 'frame_done')
            socket.send_json(dict(type='end'))
            self.assertEqual(socket.receive_json()['type'], 'done')

if __name__ == '__main__':
    unittest.main()