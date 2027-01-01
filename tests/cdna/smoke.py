"""Run inside a CUDA container using the experimental ZLUDA driver."""
import ctypes as c
import sys

ptx = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry halves(.param .u64 output) {
    .reg .u32 %r<8>;
    .reg .u64 %d<4>;
    .reg .pred %p;
    ld.param.u64 %d0, [output];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %laneid;
    setp.lt.u32 %p, %r0, 35;
    vote.sync.ballot.b32 %r2, %p, 0xffffffff;
    shfl.sync.idx.b32 %r3, %r0, 7, 31, 0xffffffff;
    redux.sync.add.u32 %r4, %r0, 0xffffffff;
    mul.wide.u32 %d1, %r0, 16;
    add.u64 %d2, %d0, %d1;
    st.global.v4.u32 [%d2], {%r1,%r2,%r3,%r4};
    ret;
}
"""
if len(sys.argv) == 2 and sys.argv[1] != "--mfma":
    from pathlib import Path
    Path(sys.argv[1]).write_bytes(ptx)
    sys.exit()

driver = c.CDLL("libcuda.so.1")
def call(name, *args):
    rc = getattr(driver, name)(*args)
    if rc:
        raise RuntimeError(name, rc)

ctx, mod, fn = (c.c_void_p() for _ in range(3))
ptr = c.c_uint64()
out = (c.c_uint32 * 256)()
call("cuInit", 0)
call("cuCtxCreate_v2", c.byref(ctx), 0, 0)
try:
    call("cuModuleLoadData", c.byref(mod), ptx)
    call("cuModuleGetFunction", c.byref(fn), mod, b"halves")
    call("cuMemAlloc_v2", c.byref(ptr), c.c_size_t(c.sizeof(out)))
    args = (c.c_void_p * 1)(c.addressof(ptr))
    call("cuLaunchKernel", fn, 1, 1, 1, 64, 1, 1, 0, None, args, None)
    call("cuCtxSynchronize")
    call("cuMemcpyDtoH_v2", out, ptr, c.c_size_t(c.sizeof(out)))
    for i in range(64):
        base = i & 32
        expected = [i % 32, 7 if base else 0xffffffff, base+7, 496+32*base]
        actual = out[4*i:4*i+4]
        if actual != expected:
            raise AssertionError((i, actual, expected))
    print("PASS: 64 lanes, two logical warps")
    from pathlib import Path
    name = "mma_m16n8k16_f32_f16_f16_f32"
    fixture = Path(__file__).resolve().parents[2] / "ptx/src/test/spirv_run" / (name + ".ptx")
    call("cuModuleLoadData", c.byref(mod), fixture.read_bytes())
    call("cuModuleGetFunction", c.byref(fn), mod, name.encode())
    values = (c.c_float * 256)()
    for count in (32, 64):
        call("cuMemsetD8_v2", ptr, 0xff, c.c_size_t(c.sizeof(values)))
        call("cuLaunchKernel", fn, 1, 1, 1, count, 1, 1, 0, None, args, None)
        call("cuCtxSynchronize")
        call("cuMemcpyDtoH_v2", values, ptr, c.c_size_t(c.sizeof(values)))
        for lane in range(count):
            base = lane & 32
            for j in range(4):
                row = (lane % 32) // 4 + 8 * (j // 2)
                col = 2 * (lane % 4) + j % 2
                ref = lane * 8 + j
                for k in range(16):
                    # Both packed FP16 operands reverse the two elements.
                    offset = (k % 8) // 2
                    a = 8 * (base + (row % 8) * 4 + offset) + 2 * (row // 8) + 4 * (k // 8)
                    b = 8 * (base + col * 4 + offset) + 2 * (k // 8)
                    ref += (a + 1 - k % 2) * (b + 1 - k % 2)
                if values[4 * lane + j] != ref:
                    raise AssertionError((count, lane, j, values[4 * lane + j], ref))
        print(f"PASS: FP16 MMA, {count} lanes")
    if "--mfma" in sys.argv:
        from mma_cases import run_hardware
        run_hardware(c, call, ptr)
finally:
    call("cuCtxDestroy_v2", ctx)
