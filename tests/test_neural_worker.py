import sys
import unittest
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.core import neural_worker as module
from src.core.jobs import JobController, Cancelled
from src.core.neural_bridge import BridgeSessionDiagnostics


class FakeWorker:
    generation=0
    process=None
    def __init__(self): self.opens=0; self.calls=0; self.failures=0; self.frames=0
    def stop(self): self.process=None
    def call(self,request,controller,**kwargs):
        if controller.cancel.is_set(): raise Cancelled('cancelled')
        if request['op']=='open':
            self.opens+=1; self.frames=0
            self.generation+=1
            self.process=SimpleNamespace(poll=lambda:None,pid=1234)
        elif request['op'] in ('process', 'evaluate_float'):
            self.calls+=1
            if self.failures:
                self.failures-=1; self.stop(); raise module.WorkerLost(module.RECOVERY_CODE)
            self.frames+=1
        return dict(diagnostics=BridgeSessionDiagnostics(gpu_mode=True,memory_path='shared',frames=self.frames,feature_evaluations=self.frames),
                    timings={},status={},logs=[])


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.worker=FakeWorker()
        patcher=patch.object(module,'WORKER',self.worker); patcher.start(); self.addCleanup(patcher.stop)
        self.kwargs=dict(output_width=64,output_height=64,frame_count=1,native_settings={},
                         runtime_bundle={},factor=1,mode={},controller=JobController())
        self.pixels=np.zeros((64,64,4),np.uint8)

    def test_reset_frame_retries_once_and_next_job_remains_usable(self):
        self.worker.failures=1
        session=module.RemoteFrameSession(**self.kwargs)
        try:
            session.process(index=0,rgba=self.pixels,reset=True,pts=0)
            self.assertEqual((self.worker.opens,self.worker.calls),(2,2))
            session.close()
        finally: session.abort()
        self.assertEqual(session.completed_frames,1)

    def test_repeated_failure_is_bounded(self):
        self.worker.failures=2
        session=module.RemoteFrameSession(**self.kwargs)
        try:
            with self.assertRaises(module.WorkerLost):
                session.process(index=0,rgba=self.pixels,reset=True,pts=0)
            self.assertEqual((self.worker.opens,self.worker.calls),(2,2))
        finally: session.abort()

    def test_temporal_caller_requests_replay_instead_of_resetting_history(self):
        self.worker.failures=1
        session=module.RemoteFrameSession(**self.kwargs,recover_reset_frames=False)
        try:
            with self.assertRaises(module.WorkerLost):
                session.process(index=0,rgba=self.pixels,reset=True,pts=0)
            self.assertEqual(self.worker.opens,1)
        finally: session.abort()

    def test_cancelled_request_is_not_retried(self):
        session=module.RemoteFrameSession(**self.kwargs)
        self.kwargs['controller'].stop()
        try:
            with self.assertRaises(Cancelled):
                session.process(index=0,rgba=self.pixels,reset=True,pts=0)
            self.assertEqual(self.worker.opens,1)
        finally: session.abort()

    def test_pipeline_conversion_alpha_and_slot_reuse(self):
        session=module.RemoteFrameSession(**self.kwargs,pipelined_frames=True)
        try:
            pixels=np.arange(64*64*4,dtype=np.uint32).astype(np.uint8).reshape(64,64,4)
            ticket=session.prepare_frame(index=0,rgba=pixels,reset=True,pts=17)
            source,destination,alpha,_=session._slots[ticket.slot]
            expected=np.empty_like(source)
            np.multiply(pixels[...,:3],1.0/255.0,out=expected,casting='unsafe')
            np.testing.assert_array_equal(source,expected)
            np.testing.assert_array_equal(alpha,pixels[...,3])
            destination[:]=source
            session.evaluate_frame(ticket)
            result,pts=session.finish_frame(ticket)
            expected_rgb=np.empty_like(pixels[...,:3])
            np.copyto(expected_rgb,np.clip(expected,0.0,1.0)*255.0,casting='unsafe')
            np.testing.assert_array_equal(result[...,:3],expected_rgb)
            np.testing.assert_array_equal(result[...,3],pixels[...,3])
            self.assertEqual(pts,17)
            self.assertTrue(all(item is None for item in session._tickets))
            session.close()
        finally: session.abort()

    def test_pipeline_packed_output_preserves_alpha_and_pts(self):
        session=module.RemoteFrameSession(**self.kwargs,pipelined_frames=True)
        try:
            pixels=np.arange(64*64*4,dtype=np.uint32).astype(np.uint8).reshape(64,64,4)
            ticket=session.prepare_frame(index=0,rgba=pixels,reset=True,pts=23)
            destination=session._slots[ticket.slot][1]
            packed=destination.view(np.uint8).reshape(-1)[:pixels.size].reshape(pixels.shape)
            packed[:]=73
            original=self.worker.call
            def call(request,*args,**kwargs):
                response=original(request,*args,**kwargs)
                if request['op']=='evaluate_float': response['packed']=True
                return response
            with patch.object(self.worker,'call',side_effect=call): session.evaluate_frame(ticket)
            result,pts=session.finish_frame(ticket)
            np.testing.assert_array_equal(result[...,:3],73)
            np.testing.assert_array_equal(result[...,3],pixels[...,3])
            self.assertEqual(pts,23)
            self.assertTrue(ticket.packed)
            session.close()
        finally: session.abort()

    def test_pipeline_order_and_failure_poison(self):
        session=module.RemoteFrameSession(**self.kwargs,pipelined_frames=True)
        try:
            first=session.prepare_frame(index=0,rgba=self.pixels,reset=True,pts=0)
            second=session.prepare_frame(index=1,rgba=self.pixels,reset=False,pts=1)
            session.evaluate_frame(first)
            with self.assertRaises(ValueError): session.evaluate_frame(first)
            self.worker.failures=1
            with self.assertRaises(module.WorkerLost): session.evaluate_frame(second)
            with self.assertRaises(module.WorkerLost): session.finish_frame(first)
        finally: session.abort()

    def test_pipeline_slot_wait_observes_cancellation(self):
        session=module.RemoteFrameSession(**self.kwargs,pipelined_frames=True)
        try:
            for i in range(3): session.prepare_frame(index=i,rgba=self.pixels,reset=i==0,pts=i)
            errors=[]
            def wait_for_slot():
                try: session.prepare_frame(index=3,rgba=self.pixels,reset=False,pts=3)
                except BaseException as exc: errors.append(exc)
            thread=threading.Thread(target=wait_for_slot)
            thread.start()
            self.kwargs['controller'].stop()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors),1)
            self.assertIsInstance(errors[0],Cancelled)
        finally: session.abort()

    def test_worker_lock_wait_observes_cancellation(self):
        worker=module.Worker()
        controller=JobController()
        worker.lock.acquire()
        errors=[]
        def wait_for_lock():
            try: worker.call({},controller)
            except BaseException as exc: errors.append(exc)
        thread=threading.Thread(target=wait_for_lock)
        try:
            thread.start()
            controller.stop()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors),1)
            self.assertIsInstance(errors[0],Cancelled)
        finally:
            worker.lock.release()
            thread.join(timeout=2)

    def test_video_worker_retries_only_fatal_failures(self):
        @dataclass
        class Result:
            output_path: str
        lost=module.WorkerLost('died')
        attempts=[]
        def convert(request,*args,**kwargs):
            attempts.append(request)
            target=Path(request['output_dir'])/'result.mp4'
            target.write_bytes(b'video')
            if len(attempts)==1: raise lost
            return {'result':Result(str(target))}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.worker,'call',side_effect=convert) as call:
                result=module.worker_video('input',None,directory,JobController(),None)
                self.assertEqual(Path(result.output_path).read_bytes(),b'video')
                self.assertEqual(call.call_count,2)
                self.assertEqual([p.name for p in Path(directory).iterdir()],['result.mp4'])
            with patch.object(self.worker,'call',side_effect=ValueError('bad options')) as call:
                with self.assertRaises(ValueError): module.worker_video('input',None,directory,JobController(),None)
                self.assertEqual(call.call_count,1)


if __name__=='__main__': unittest.main()
