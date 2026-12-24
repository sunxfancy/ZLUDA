"""Run against an explicitly selected CUDA driver or cuBLAS shared library."""
import ctypes as c
import sys
import unittest

kind, library = sys.argv[1:]
lib = c.CDLL(library)

def call(name, *args):
    status = getattr(lib, name)(*args)
    if status:
        raise RuntimeError(f"{name} returned {status}")

class Regression(unittest.TestCase):
    @unittest.skipUnless(kind == "driver", "requires driver")
    def test_pitched_d32(self):
        call("cuInit", 0)
        ctx = c.c_void_p()
        call("cuCtxCreate_v2", c.byref(ctx), 0, 0)
        self.addCleanup(call, "cuCtxDestroy_v2", ctx)
        addr = c.c_uint64()
        call("cuMemAlloc_v2", c.byref(addr), c.c_size_t(48))
        self.addCleanup(call, "cuMemFree_v2", addr)
        call("cuMemsetD8_v2", addr, 0xa5, c.c_size_t(48))
        call("cuMemsetD2D32_v2", addr, c.c_size_t(24), c.c_uint32(0x12345678),
             c.c_size_t(3), c.c_size_t(2))
        data = (c.c_uint32 * 12)()
        call("cuMemcpyDtoH_v2", data, addr, c.c_size_t(48))
        self.assertEqual(list(map(hex, data)), list(map(hex, ([0x12345678]*3 + [0xa5a5a5a5]*3)*2)))

    @unittest.skipUnless(kind == "driver", "requires driver")
    def test_async_d32(self):
        call("cuInit", 0)
        ctx = c.c_void_p()
        call("cuCtxCreate_v2", c.byref(ctx), 0, 0)
        self.addCleanup(call, "cuCtxDestroy_v2", ctx)
        stream = c.c_void_p()
        call("cuStreamCreate", c.byref(stream), 1)
        self.addCleanup(call, "cuStreamDestroy_v2", stream)
        addr = c.c_uint64()
        call("cuMemAlloc_v2", c.byref(addr), c.c_size_t(48))
        self.addCleanup(call, "cuMemFree_v2", addr)
        for width in (3, 6):
            with self.subTest(width=width):
                call("cuMemsetD8Async", addr, 0xa5, c.c_size_t(48), stream)
                call("cuMemsetD2D32Async", addr, c.c_size_t(24), c.c_uint32(0xfedcba98),
                     c.c_size_t(width), c.c_size_t(2), stream)
                call("cuStreamSynchronize", stream)
                data = (c.c_uint32 * 12)()
                call("cuMemcpyDtoH_v2", data, addr, c.c_size_t(48))
                row = [0xfedcba98] * width + [0xa5a5a5a5] * (6 - width)
                self.assertEqual(list(data), row * 2)

    @unittest.skipUnless(kind == "blas", "requires cuBLAS")
    def test_pointer_mode(self):
        handles = []
        for _ in range(2):
            h = c.c_void_p()
            call("cublasCreate_v2", c.byref(h))
            self.addCleanup(call, "cublasDestroy_v2", h)
            handles.append(h)

        def mode(handle):
            result = c.c_int(-1)
            call("cublasGetPointerMode_v2", handle, c.byref(result))
            return result.value

        self.assertEqual(mode(handles[0]), 0)
        call("cublasSetPointerMode_v2", handles[0], 1)
        self.assertEqual(mode(handles[0]), 1)
        self.assertEqual(mode(handles[1]), 0)
        call("cublasSetPointerMode_v2", handles[0], 0)
        self.assertEqual(mode(handles[0]), 0)

if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
