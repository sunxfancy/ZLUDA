"""Exercise distinct mip levels with the CUDA driver DLL or shared library in argv[1]."""
import ctypes as c
import struct
import sys
import unittest
from contextlib import ExitStack

PTX = b""".version 5.0
.target sm_35
.address_size 64
.visible .entry read_level(.param .u64 output, .param .u64 texture, .param .f32 level) {
    .reg .b64 out, obj;
    .reg .f32 x, y, lod, r, g, b, a;
    ld.param.u64 out, [output];
    ld.param.u64 obj, [texture];
    ld.param.f32 lod, [level];
    mov.f32 x, 0f3f000000;
    mov.f32 y, 0f3f000000;
    tex.level.2d.v4.f32.f32 {r,g,b,a}, [obj,{x,y}], lod;
    st.global.v4.f32 [out], {r,g,b,a};
    ret;
}
"""

P = c.c_void_p
Z = c.c_size_t
U = c.c_uint
class ArrayDesc(c.Structure):
    _fields_ = [('width', Z), ('height', Z), ('depth', Z), ('format', U),
                ('channels', U), ('flags', U)]

class Copy2D(c.Structure):
    _fields_ = [(side + name, typ) for side in ('src', 'dst')
                for name, typ in [('X', Z), ('Y', Z), ('Type', U), ('Host', P),
                                  ('Device', P), ('Array', P), ('Pitch', Z)]] + [
                    ('width', Z), ('height', Z)]

class TextureLevel(unittest.TestCase):
    def test_mip_levels(self):
        def call(name, *args):
            self.assertEqual(getattr(driver, name)(*args), 0, name)

        def handle(name, *args):
            value = P()
            call(name, c.byref(value), *args)
            return value

        with ExitStack() as cleanup:
            call('cuInit', 0)
            ctx = handle('cuCtxCreate_v2', 0, 0)
            cleanup.callback(call, 'cuCtxDestroy_v2', ctx)
            module = handle('cuModuleLoadData', PTX)
            cleanup.callback(call, 'cuModuleUnload', module)
            kernel = handle('cuModuleGetFunction', module, b'read_level')
            mipmap = handle('cuMipmappedArrayCreate', c.byref(ArrayDesc(4, 4, 0, 32, 4, 0)), 3)
            cleanup.callback(call, 'cuMipmappedArrayDestroy', mipmap)
            colors = [(1., 2., 3., 4.), (11., 12., 13., 14.), (21., 22., 23., 24.)]
            for level, color in enumerate(colors):
                size = 4 >> level
                array = handle('cuMipmappedArrayGetLevel', mipmap, level)
                pixels = c.create_string_buffer(struct.pack('<4f', *color) * size**2)
                copy = Copy2D(srcType=1, srcHost=c.addressof(pixels), srcPitch=size*16,
                              dstType=3, dstArray=array, width=size*16, height=size)
                call('cuMemcpy2D_v2', c.byref(copy))
            resource = c.create_string_buffer(160)
            struct.pack_into('<I4xQ', resource, 0, 1, mipmap.value)
            desc = c.create_string_buffer(128)
            struct.pack_into('<3I', desc, 0, 1, 1, 1)  # Clamp.
            struct.pack_into('<I', desc, 16, 2)  # Normalized coordinates.
            struct.pack_into('<f', desc, 36, 2.)  # Maximum mip level.
            tex = handle('cuTexObjectCreate', resource, desc, None)
            cleanup.callback(call, 'cuTexObjectDestroy', tex)
            out = handle('cuMemAlloc_v2', Z(32))
            cleanup.callback(call, 'cuMemFree_v2', out)
            for level, color in enumerate(colors):
                lod = c.c_float(level)
                args = (P*3)(c.addressof(out), c.addressof(tex), c.addressof(lod))
                call('cuMemsetD8_v2', out, 0xa5, Z(32))
                call('cuLaunchKernel', kernel, 1, 1, 1, 1, 1, 1, 0, None, args, None)
                call('cuCtxSynchronize')
                data = c.create_string_buffer(32)
                call('cuMemcpyDtoH_v2', data, out, Z(32))
                self.assertEqual(data.raw, struct.pack('<4f', *color) + b'\xa5'*16)

if __name__ == '__main__':
    driver = c.CDLL(sys.argv.pop(1))
    unittest.main()
