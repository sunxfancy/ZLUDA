"""Small PTX probes shared by the offline and hardware tests."""
import itertools

FORMATS = {
    ("bf16", "bf16"): "f32_16x16x16_bf16",
    ("s8", "s8"): "i32_16x16x32_i8",
}
for x, y in itertools.product(("e4m3", "e5m2"), repeat=2):
    names = {"e4m3": "fp8", "e5m2": "bf8"}
    FORMATS[x, y] = f"f32_16x16x32_{names[x]}_{names[y]}"


def kernel(x, y):
    k = 16 if x == "bf16" else 32
    dtype = "s32" if x == "s8" else "f32"
    return f""".version 8.4
.target sm_89
.address_size 64
.visible .entry test_mma(.param .u64 output, .param .u32 x, .param .u32 y)
{{
    .reg .u64 %addr, %offset;
    .reg .u32 %id;
    .reg .b32 %a, %b;
    .reg .{dtype} %c;
    .reg .{dtype} %d<4>;
    ld.param.u64 %addr, [output];
    ld.param.u32 %a, [x];
    ld.param.u32 %b, [y];
    mov.u32 %id, %tid.x;
    mov.{dtype} %c, {"1" if dtype == "s32" else "0f3f800000"};
    mma.sync.aligned.m16n8k{k}.row.col.{dtype}.{x}.{y}.{dtype}
        {{%d0,%d1,%d2,%d3}}, {{%a,%a,%a,%a}}, {{%b,%b}}, {{%c,%c,%c,%c}};
    mul.wide.u32 %offset, %id, 16;
    add.u64 %addr, %addr, %offset;
    st.global.v4.{dtype} [%addr], {{%d0,%d1,%d2,%d3}};
    ret;
}}
""".encode()


def run_hardware(c, call, ptr):
    # Packed representations of -1 and +2. Different encodings catch
    # accidentally swapped A/B formats in the mixed cases.
    minus = {"bf16": 0xbf80bf80, "s8": 0xffffffff, "e4m3": 0xb8b8b8b8, "e5m2": 0xbcbcbcbc}
    twice = {"bf16": 0x40004000, "s8": 0x02020202, "e4m3": 0x40404040, "e5m2": 0x40404040}
    for x, y in FORMATS:
        mod, fn = c.c_void_p(), c.c_void_p()
        call("cuModuleLoadData", c.byref(mod), kernel(x, y))
        call("cuModuleGetFunction", c.byref(fn), mod, b"test_mma")
        values = ((c.c_int32 if x == "s8" else c.c_float) * 256)()
        cases = [(minus[x], twice[y], 1 - (32 if x == "bf16" else 64))]
        if x == "e4m3":
            # 448 is finite in PTX but too large for gfx942 FNUZ.
            cases.append((0x7e7e7e7e, twice[y], 1 + 448 * 2 * 32))
        for a, b, expected in cases:
            ax, bx = c.c_uint32(a), c.c_uint32(b)
            args = (c.c_void_p * 3)(c.addressof(ptr), c.addressof(ax), c.addressof(bx))
            for count in (32, 64):
                call("cuMemsetD8_v2", ptr, 0, c.c_size_t(c.sizeof(values)))
                call("cuLaunchKernel", fn, 1, 1, 1, count, 1, 1, 0, None, args, None)
                call("cuCtxSynchronize")
                call("cuMemcpyDtoH_v2", values, ptr, c.c_size_t(c.sizeof(values)))
                for i, value in enumerate(values[:4*count]):
                    if value != expected:
                        raise AssertionError((x, y, count, i, value, expected))
        print("PASS", x, y)
