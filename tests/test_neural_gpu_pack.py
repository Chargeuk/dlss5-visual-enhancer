"""Focused CUDA pack parity and fallback tests; CUDA parity needs an NVIDIA driver."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.core.neural_bridge import _CudaDriver, CudaFrameBuffers, NeuralBridgeError, NeuralBridgeManager


class PackTests(unittest.TestCase):
    def test_failed_pack_downloads_same_evaluation_once(self):
        class Driver:
            def __init__(self): self.downloaded=[]
            def upload(self, pointer, array): pass
            def alloc(self, size): return 3
            def pack_rgb(self, *args): raise NeuralBridgeError('packing unavailable')
            def synchronize(self): pass
            def download(self, array, pointer):
                self.downloaded.append(pointer)
                array.fill(.25)
        driver=Driver()
        buffers=CudaFrameBuffers(driver, 12, 1, 2)
        manager=NeuralBridgeManager()
        manager._cuda_driver=driver
        calls=[]
        manager._library=SimpleNamespace(dlss5nr_process_cuda_v6=lambda *args: calls.append(args) or 1)
        source=np.zeros((2,2,3),np.float32)
        destination=np.empty_like(source)
        packed=np.empty((2,2,4),np.uint8)
        with patch.object(manager, '_render_parameters', return_value=SimpleNamespace(nr_passes=1)), \
             patch.object(manager, '_call_with_watchdog', side_effect=lambda label, fn, *a, **kw: fn()):
            # ctypes.byref requires a real structure; only nr_passes is inspected here.
            from src.core.neural_bridge import RenderParametersV6
            params=RenderParametersV6(); params.nr_passes=1
            with patch.object(manager, '_render_parameters', return_value=params):
                manager.process_cuda(source,destination,buffers,{},False,packed_destination=packed)
        self.assertEqual(len(calls),1)
        self.assertEqual(driver.downloaded,[2])
        self.assertFalse(buffers.last_pack['packed'])
        np.testing.assert_array_equal(destination,np.full_like(destination,.25))

    def test_barrier_precedes_pack_and_failed_packed_readback_uses_float(self):
        events=[]
        class Driver:
            def upload(self, pointer, array): events.append('upload')
            def alloc(self, size): events.append('alloc'); return 3
            def pack_rgb(self, *args): events.append('pack')
            def synchronize(self): events.append('synchronize')
            def download(self, array, pointer):
                events.append(('download',pointer))
                if pointer == 3:
                    array.fill(99)  # Simulate a partial write into aliased scratch.
                    raise NeuralBridgeError('packed readback failed')
                array.fill(.375)
        driver=Driver()
        buffers=CudaFrameBuffers(driver,12,1,2)
        manager=NeuralBridgeManager()
        manager._cuda_driver=driver
        manager._library=SimpleNamespace(dlss5nr_process_cuda_v6=lambda *args: events.append('evaluate') or 1)
        source=np.zeros((2,2,3),np.float32)
        destination=np.empty_like(source)
        packed=destination.view(np.uint8).reshape(-1)[:16].reshape(2,2,4)
        from src.core.neural_bridge import RenderParametersV6
        params=RenderParametersV6(); params.nr_passes=1
        with patch.object(manager, '_render_parameters', return_value=params), \
             patch.object(manager, '_call_with_watchdog', side_effect=lambda label, fn, *a, **kw: fn()):
            manager.process_cuda(source,destination,buffers,{},False,packed_destination=packed)
        self.assertEqual(events,['upload','evaluate','synchronize','alloc','pack',('download',3),('download',2)])
        self.assertFalse(buffers.last_pack['packed'])
        self.assertTrue(buffers.last_pack['attempted'])
        np.testing.assert_array_equal(destination,np.full_like(destination,.375))

    def test_cuda_matches_numpy_boundaries_and_special_values(self):
        try: driver=_CudaDriver(0)
        except (NeuralBridgeError, OSError, AttributeError) as exc: self.skipTest(str(exc))
        src=dst=0
        try:
            boundaries=np.arange(256,dtype=np.float32)/np.float32(255)
            values=np.concatenate([boundaries, np.nextafter(boundaries,np.float32(-np.inf)),
                np.nextafter(boundaries,np.float32(np.inf)), np.array([-np.inf,np.inf,np.nan,-1,2],np.float32)])
            values=np.resize(values, ((len(values)+2)//3)*3).reshape(-1,1,3)
            expected=np.empty_like(values,dtype=np.uint8)
            with np.errstate(invalid='ignore'):
                np.copyto(expected,np.clip(values,0,1)*np.float32(255),casting='unsafe')
            output=np.empty((*values.shape[:2],4),np.uint8)
            src=driver.alloc(values.nbytes); dst=driver.alloc(output.nbytes)
            driver.upload(src,values)
            driver.pack_rgb(src,dst,values.shape[0])
            driver.download(output,dst)
            np.testing.assert_array_equal(output[...,:3],expected)
        finally:
            if dst: driver.free(dst)
            if src: driver.free(src)
            driver.close()
