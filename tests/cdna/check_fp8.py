"""Run the actual packed conversion bodies on CPU for all 65,536 input pairs."""
import pathlib
import subprocess
import sys
import tempfile

src = (pathlib.Path(sys.argv[1]) / "ptx/lib/zluda_ptx_impl.cpp").read_text()
start = src.index("    __device__ static inline uint16_t e4m3_half_bits")
code = """
#include <bit>
#include <cmath>
#include <cstdint>
#include <cassert>
#define __device__
#define FUNC(x) x
using __half2 = uint32_t;
using __hip_fp8x2_e4m3 = uint16_t;
using __hip_fp8x2_e5m2 = uint16_t;
""" + src[start:src.index("#else", start)] + """
int main() {
    for (unsigned pair = 0; pair < 65536; ++pair) {
        assert(cvt_rn_f16x2_e5m2x2(pair) == ((pair & 255) * 256 + (pair >> 8) * 16777216u));
        auto bits = cvt_rn_f16x2_e4m3x2(pair);
        for (unsigned i : {0u, 1u}) {
            unsigned x = (pair >> (8*i)) & 255, exp = (x >> 3) & 15;
            auto v = std::bit_cast<_Float16>(uint16_t(bits >> (16*i)));
            if ((x & 127) == 127) assert(std::isnan(float(v)));
            else {
                double ref = std::ldexp((exp ? 8 : 0) + int(x & 7), (exp ? int(exp) : 1) - 10);
                assert(std::abs(float(v)) == ref && std::signbit(float(v)) == bool(x & 128));
            }
        }
    }
}
"""
with tempfile.TemporaryDirectory() as tmp:
    exe = pathlib.Path(tmp) / "test"
    subprocess.run(["clang++", "-std=c++20", "-include", "initializer_list",
                    "-x", "c++", "-", "-o", exe], input=code, text=True, check=True)
    subprocess.run([exe], check=True)
