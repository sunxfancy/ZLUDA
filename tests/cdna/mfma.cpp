// CPU model of the two hardware operations used by the real fragment adapter.
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

using Half = _Float16 __attribute__((ext_vector_type(4)));
struct float4 { using Native_vec_ = float __attribute__((ext_vector_type(4))); };
struct uint4 { using Native_vec_ = unsigned __attribute__((ext_vector_type(4))); };
struct uint2 { using Native_vec_ = unsigned __attribute__((ext_vector_type(2))); };
static thread_local unsigned lane;
static std::barrier sync_point(64);

static int gather(unsigned offset, int value)
{
    static int words[64];
    assert(offset < 256 && offset % 4 == 0);
    words[lane] = value;
    sync_point.arrive_and_wait();
    int out = words[offset / 4];
    sync_point.arrive_and_wait();
    return out;
}

static float4::Native_vec_ mfma(Half a, Half b, float4::Native_vec_ c, int, int, int)
{
    static Half rows[64], cols[64];
    rows[lane] = a;
    cols[lane] = b;
    sync_point.arrive_and_wait();
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 16; ++k)
            c[i] += float(rows[16*(k/4) + 4*(lane/16) + i][k%4])
                  * float(cols[16*(k/4) + lane%16][k%4]);
    sync_point.arrive_and_wait();
    return c;
}

using Short4 = short __attribute__((ext_vector_type(4)));
using Int4 = int __attribute__((ext_vector_type(4)));

static float4::Native_vec_ bf16(Short4 x, Short4 y, float4::Native_vec_ c, int, int, int)
{
    Half a, b;
    for (int i = 0; i < 4; ++i) {
        a[i] = std::bit_cast<float>(uint32_t(x[i]) << 16);
        b[i] = std::bit_cast<float>(uint32_t(y[i]) << 16);
    }
    return mfma(a, b, c, 0, 0, 0);
}

static float decode(unsigned code, int bits, bool fnuz = false)
{
    unsigned mag = code & 127, step = 1u << bits;
    int exp = mag / step;
    int bias = (bits == 3 ? 7 : 15) + fnuz;
    float value = std::ldexp(float((mag % step) + (exp ? step : 0)),
                             (exp ? exp : 1) - bias - bits);
    return code & 128 ? -value : value;
}

template<int X, int Y, class Vec>
static Vec k32(int64_t a, int64_t b, Vec c, int, int, int)
{
    static uint64_t rows[64], cols[64];
    rows[lane] = a;
    cols[lane] = b;
    sync_point.arrive_and_wait();
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 32; ++k) {
            uint8_t x = rows[16*(k/8) + 4*(lane/16) + i] >> (8*(k%8));
            uint8_t y = cols[16*(k/8) + lane%16] >> (8*(k%8));
            if constexpr (X == 0) c[i] += int8_t(x) * int8_t(y);
            else c[i] += decode(x, X) * decode(y, Y);
        }
    sync_point.arrive_and_wait();
    return c;
}

#define __builtin_amdgcn_mfma_f32_16x16x16bf16_1k bf16
#define __builtin_amdgcn_mfma_i32_16x16x32_i8 k32<0,0>
#define __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8 k32<3,3>
#define __builtin_amdgcn_mfma_f32_16x16x32_fp8_bf8 k32<3,2>
#define __builtin_amdgcn_mfma_f32_16x16x32_bf8_fp8 k32<2,3>
#define __builtin_amdgcn_mfma_f32_16x16x32_bf8_bf8 k32<2,2>
#define __device__
#define __lane_id() ::lane
#define __builtin_amdgcn_ds_bpermute gather
#define __builtin_amdgcn_mfma_f32_16x16x16f16 mfma
#include "../../ptx/lib/cdna_mfma.h"

int main()
{
    for (unsigned code = 0; code < 256; ++code) {
        for (int bits : {2,3}) {
            bool exact = true;
            auto word = code * 0x01010101u;
            auto converted = bits == 3 ? to_fnuz<false>(word, exact) : to_fnuz<true>(word, exact);
            assert(exact == (code != 128 && (code & 127) < (bits == 3 ? 120 : 124)));
            if (exact) {
                assert(converted == (converted & 255) * 0x01010101u);
                assert(decode(code, bits) == decode(converted & 255, bits, true));
            }
        }
    }
    std::vector<std::jthread> workers;
    for (unsigned id = 0; id < 64; ++id) workers.emplace_back([id] {
        lane = id;
        int warp = id / 32, r = (id % 32) / 4, t = 2*(id % 4);
        auto a = [=](int m, int k) { return (13*m + 7*k + 5*warp) % 19 - 9; };
        auto b = [=](int n, int k) { return (3*n + 11*k + 9*warp) % 23 - 11; };
        auto pack = [](int x, int y) {
            using Pair = _Float16 __attribute__((ext_vector_type(2)));
            return std::bit_cast<unsigned>(Pair{_Float16(x), _Float16(y)});
        };
        uint4::Native_vec_ av;
        uint2::Native_vec_ bv;
        float4::Native_vec_ cv;
        for (int i = 0; i < 4; ++i) {
            int m = r + 8*(i%2), k = t + 8*(i/2);
            av[i] = pack(a(m,k), a(m,k+1));
            cv[i] = float(id*4+i);
        }
        for (int i = 0; i < 2; ++i) {
            int k = t + 8*i;
            bv[i] = pack(b(r,k), b(r,k+1));
        }
        auto result = cdna_mma_f16(av, bv, cv);
        for (int i = 0; i < 4; ++i) {
            float ref = cv[i];
            for (int k = 0; k < 16; ++k)
                ref += a(r+8*(i/2), k) * b(t+i%2, k);
            assert(result[i] == ref);
        }
        auto as_bf16 = [](unsigned word) {
            auto pair = std::bit_cast<_Float16 __attribute__((ext_vector_type(2)))>(word);
            return (std::bit_cast<unsigned>(float(pair[0])) >> 16)
                 | (std::bit_cast<unsigned>(float(pair[1])) & 0xffff0000u);
        };
        for (int i = 0; i < 4; ++i) av[i] = as_bf16(av[i]);
        for (int i = 0; i < 2; ++i) bv[i] = as_bf16(bv[i]);
        auto brain = cdna_mma_bf16(av, bv, cv);
        for (int j = 0; j < 4; ++j) assert(brain[j] == result[j]);

        auto check = [&]<int X, int Y>() {
            auto pack4 = [](auto value, int row, int start, int bits) {
                unsigned word = 0;
                for (int i = 0; i < 4; ++i) {
                    int n = value(row, start+i);
                    // Use signed integers or exact powers of two for FP8.
                    unsigned code = bits ? ((n < 0 ? 128u : 0u) |
                        ((unsigned(bits == 3 ? 7 : 15) + (std::abs(n)%3)) << bits)) : uint8_t(n);
                    word |= code << (8*i);
                }
                return word;
            };
            for (int i = 0; i < 4; ++i) av[i] = pack4(a, r+8*(i%2), 2*t+16*(i/2), X);
            for (int i = 0; i < 2; ++i) bv[i] = pack4(b, r, 2*t+16*i, Y);
            float4::Native_vec_ out;
            if constexpr (X == 0) {
                auto ints = cdna_mma_s8(av, bv, __builtin_convertvector(cv, uint4::Native_vec_));
                out = __builtin_convertvector(std::bit_cast<Int4>(ints), float4::Native_vec_);
            } else out = cdna_mma_fp8<X == 2, Y == 2>(av, bv, cv);
            auto value = [](int n) { return X ? (n < 0 ? -1 : 1) * (1 << (std::abs(n)%3)) : n; };
            for (int j = 0; j < 4; ++j) {
                float ref = cv[j];
                for (int k = 0; k < 32; ++k)
                    ref += value(a(r + 8*(j/2), k)) * value(b(t + j%2, k));
                assert(out[j] == ref);
            }
        };
        check.operator()<0,0>();
        check.operator()<3,3>();
        check.operator()<3,2>();
        check.operator()<2,3>();
        check.operator()<2,2>();
    });
}
