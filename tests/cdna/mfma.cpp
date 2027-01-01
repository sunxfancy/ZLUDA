// CPU model of the two hardware operations used by the real fragment adapter.
#include <barrier>
#include <bit>
#include <cassert>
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

#define __device__
#define __lane_id() ::lane
#define __builtin_amdgcn_ds_bpermute gather
#define __builtin_amdgcn_mfma_f32_16x16x16f16 mfma
#include "../../ptx/lib/cdna_mfma.h"

int main()
{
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
    });
}
