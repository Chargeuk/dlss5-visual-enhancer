"""Finish OpenCV motion on the OpenCL queue that owns its UMat."""
import ctypes as ct

import cv2
import numpy as np

_SOURCE = r"""
__kernel void finish(__global const float2 *src, __global half *dst,
                     __global uint *counts, uint n, float sx, float sy) {
    size_t i = get_global_id(0), lid = get_local_id(0);
    __local uint valid[256];
    uint ok = 0;
    if (i < n) {
        float2 v = src[i] * (float2)(sx, sy);
        ok = isfinite(v.x) && isfinite(v.y);
        if (!ok) v = (float2)(0.0f, 0.0f);
        vstore_half2_rte(v, i, dst);
    }
    valid[lid] = ok;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = 128; stride; stride >>= 1) {
        if (lid < stride) valid[lid] += valid[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (!lid) counts[get_group_id(0)] = valid[0];
}
"""


class OpenCLMotionFinisher:
    """Use OpenCV's in-order queue; no OpenCV storage escapes the call."""

    def __init__(self):
        self.cl = ct.WinDLL("OpenCL.dll")
        p, u, z = ct.c_void_p, ct.c_uint, ct.c_size_t
        specs = {
            "clGetCommandQueueInfo": (ct.c_int, [p, u, z, p, ct.POINTER(z)]),
            "clGetDeviceInfo": (ct.c_int, [p, u, z, p, ct.POINTER(z)]),
            "clCreateProgramWithSource": (p, [p, u, ct.POINTER(ct.c_char_p), ct.POINTER(z), ct.POINTER(ct.c_int)]),
            "clBuildProgram": (ct.c_int, [p, u, ct.POINTER(p), ct.c_char_p, p, p]),
            "clCreateKernel": (p, [p, ct.c_char_p, ct.POINTER(ct.c_int)]),
            "clCreateBuffer": (p, [p, ct.c_ulonglong, z, p, ct.POINTER(ct.c_int)]),
            "clSetKernelArg": (ct.c_int, [p, u, z, p]),
            "clEnqueueNDRangeKernel": (ct.c_int, [p, p, u, p, ct.POINTER(z), ct.POINTER(z), u, p, p]),
            "clEnqueueReadBuffer": (ct.c_int, [p, p, u, z, z, p, u, p, p]),
            "clReleaseMemObject": (ct.c_int, [p]), "clReleaseKernel": (ct.c_int, [p]),
            "clReleaseProgram": (ct.c_int, [p]), "clRetainContext": (ct.c_int, [p]),
            "clReleaseContext": (ct.c_int, [p]), "clRetainCommandQueue": (ct.c_int, [p]),
            "clReleaseCommandQueue": (ct.c_int, [p]),
        }
        for name, (result, arguments) in specs.items():
            fn = getattr(self.cl, name)
            fn.restype, fn.argtypes = result, arguments
        self.context = self.queue = self.program = self.kernel = None
        try:
            context, queue = cv2.UMat.context(), cv2.UMat.queue()
            if not context or not queue:
                raise RuntimeError("OpenCV did not provide an OpenCL context and queue")
            queue_context, device, properties = p(), p(), ct.c_ulonglong()
            for param, value in ((0x1090, queue_context), (0x1091, device), (0x1093, properties)):
                self._check(self.cl.clGetCommandQueueInfo(queue, param, ct.sizeof(value), ct.byref(value), None), "queue info")
            device_type = ct.c_ulonglong()
            self._check(self.cl.clGetDeviceInfo(device, 0x1000, ct.sizeof(device_type), ct.byref(device_type), None), "device info")
            if queue_context.value != context or properties.value & 1 or not device_type.value & 4:
                raise RuntimeError("OpenCV queue requires matching context, GPU and in-order execution")
            self._check(self.cl.clRetainContext(context), "retain context")
            self.context = context
            self._check(self.cl.clRetainCommandQueue(queue), "retain queue")
            self.queue = queue
            err = ct.c_int()
            source = ct.c_char_p(_SOURCE.encode("ascii"))
            self.program = self.cl.clCreateProgramWithSource(context, 1, ct.byref(source), None, ct.byref(err))
            self._check(err.value, "create program")
            self._check(self.cl.clBuildProgram(self.program, 1, ct.byref(device), None, None, None), "build program")
            self.kernel = self.cl.clCreateKernel(self.program, b"finish", ct.byref(err))
            self._check(err.value, "create kernel")
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check(code, operation):
        if code:
            raise RuntimeError(f"OpenCL {operation} failed ({code})")

    def close(self):
        for attr, release in (("kernel", "clReleaseKernel"), ("program", "clReleaseProgram"),
                              ("queue", "clReleaseCommandQueue"), ("context", "clReleaseContext")):
            value = getattr(self, attr, None)
            if value:
                getattr(self.cl, release)(value)
                setattr(self, attr, None)

    def __del__(self):
        self.close()

    def finish(self, flow, width, height, sx, sy, measure):
        # A fresh, continuous resize is needed: Python exposes offset but not step.
        if (not flow.isContinuous() or flow.isSubmatrix() or flow.offset != 0 or
                cv2.UMat.context() != self.context or cv2.UMat.queue() != self.queue):
            raise RuntimeError("OpenCV flow layout or owning queue changed")
        src = flow.handle(cv2.ACCESS_READ)
        if not src:
            raise RuntimeError("OpenCV flow has no OpenCL buffer")
        count = width * height
        groups = (count + 255) // 256
        out = np.empty((height, width, 2), dtype=np.float16)
        counts = np.empty(groups, dtype=np.uint32)
        buffers = []
        try:
            err = ct.c_int()
            for size in (out.nbytes, counts.nbytes):
                buf = self.cl.clCreateBuffer(self.context, 1, size, None, ct.byref(err))
                self._check(err.value, "create buffer")
                buffers.append(buf)
            args = (ct.c_void_p(src), ct.c_void_p(buffers[0]), ct.c_void_p(buffers[1]),
                    ct.c_uint(count), ct.c_float(sx), ct.c_float(sy))
            for index, value in enumerate(args):
                self._check(self.cl.clSetKernelArg(self.kernel, index, ct.sizeof(value), ct.byref(value)), "set argument")
            global_size, local_size = ct.c_size_t(groups * 256), ct.c_size_t(256)
            with measure("gpu_finish_kernel"):
                self._check(self.cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1, None, ct.byref(global_size),
                                                          ct.byref(local_size), 0, None, None), "enqueue kernel")
            with measure("gpu_finish_download"):
                for buf, array in zip(buffers, (out, counts)):
                    self._check(self.cl.clEnqueueReadBuffer(self.queue, buf, 1, 0, array.nbytes,
                                                            array.ctypes.data, 0, None, None), "read buffer")
            return out, int(np.sum(counts, dtype=np.uint64)) / count
        finally:
            for buf in buffers:
                self.cl.clReleaseMemObject(buf)
