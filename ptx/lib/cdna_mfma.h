#pragma once

// gfx942 and gfx950 share the 16x16 MFMA register layout. These gathers
// intentionally span all 64 lanes, unlike CUDA's warp-local shuffles.
__device__ static inline uint32_t mfma_read(uint32_t word, unsigned lane)
{
    return uint32_t(__builtin_amdgcn_ds_bpermute(lane * 4, int32_t(word)));
}

using MfmaWords = uint32_t __attribute__((ext_vector_type(2)));

template <typename Scalar, typename Vec, typename Op>
__device__ static inline Vec cdna_tile(
    uint4::Native_vec_ a, uint2::Native_vec_ b, Vec c, Op op)
{
    using Words = MfmaWords;
    unsigned lane = __lane_id();
    unsigned col = lane % 16;
    unsigned group = lane / 16;

    // Each lane owns two words (four 16-bit or eight 8-bit elements).
    // Gather both K halves before selecting a word.
    auto pair = [&](uint32_t lo, uint32_t hi, unsigned src) {
        uint32_t l = mfma_read(lo, src);
        uint32_t h = mfma_read(hi, src);
        return group < 2 ? l : h;
    };
    unsigned src = (col % 8) * 4 + 2 * (group % 2);
    unsigned bsrc = src + (col / 8) * 32;
    Words bw = {pair(b.x, b.y, bsrc), pair(b.x, b.y, bsrc + 1)};

    // Columns 0..7 carry B0 and 8..15 carry B1. Each MFMA computes
    // one warp's A against both B tiles. Only the diagonal tiles survive.
    Vec acc;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned from = (col / 8) * 32 + ((4 * group + i) % 8) * 4 + (col % 8) / 2;
        uint32_t even = pair(std::bit_cast<uint32_t>(c.x), std::bit_cast<uint32_t>(c.z), from);
        uint32_t odd = pair(std::bit_cast<uint32_t>(c.y), std::bit_cast<uint32_t>(c.w), from);
        acc[i] = std::bit_cast<Scalar>((col & 1) ? odd : even);
    }
    auto product = [&](unsigned base) {
        unsigned from = base + src;
        uint32_t x = pair(a.x, a.z, from);
        uint32_t y = pair(a.y, a.w, from);
        uint32_t z = pair(a.x, a.z, from + 1);
        uint32_t w = pair(a.y, a.w, from + 1);
        Words aw = {col < 8 ? x : y, col < 8 ? z : w};
        return op(aw, bw, acc);
    };
    Vec d0 = product(0);
    Vec d1 = product(32);
    Vec d = col < 8 ? d0 : d1;
    Vec result;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned row = (lane % 32) / 4 + (j / 2) * 8;
        unsigned from = (row / 4) * 16 + (lane / 32) * 8 + (lane % 4) * 2 + j % 2;
        uint32_t bits = 0;
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t v = mfma_read(std::bit_cast<uint32_t>(d[i]), from);
            if (row % 4 == i) bits = v;
        }
        result[j] = std::bit_cast<Scalar>(bits);
    }
    return result;
}

__device__ static inline float4::Native_vec_ cdna_mma_f16(
    uint4::Native_vec_ a, uint2::Native_vec_ b, float4::Native_vec_ c)
{
    using H = _Float16 __attribute__((ext_vector_type(4)));
    return cdna_tile<float>(a, b, c, [](MfmaWords x, MfmaWords y, float4::Native_vec_ z) {
        return __builtin_amdgcn_mfma_f32_16x16x16f16(
            std::bit_cast<H>(x), std::bit_cast<H>(y), z, 0, 0, 0);
    });
}

__device__ static inline float4::Native_vec_ cdna_mma_bf16(
    uint4::Native_vec_ a, uint2::Native_vec_ b, float4::Native_vec_ c)
{
    using H = short __attribute__((ext_vector_type(4)));
    return cdna_tile<float>(a, b, c, [](MfmaWords x, MfmaWords y, float4::Native_vec_ z) {
        return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            std::bit_cast<H>(x), std::bit_cast<H>(y), z, 0, 0, 0);
    });
}

__device__ static inline uint4::Native_vec_ cdna_mma_s8(
    uint4::Native_vec_ a, uint2::Native_vec_ b, uint4::Native_vec_ c)
{
    using I = int __attribute__((ext_vector_type(4)));
    return cdna_tile<uint32_t>(a, b, c, [](MfmaWords x, MfmaWords y, uint4::Native_vec_ z) {
        return std::bit_cast<uint4::Native_vec_>(__builtin_amdgcn_mfma_i32_16x16x32_i8(
            std::bit_cast<int64_t>(x), std::bit_cast<int64_t>(y), std::bit_cast<I>(z), 0, 0, 0));
    });
}

template <bool A5, bool B5>
__device__ static inline float4::Native_vec_ cdna_mma_fp8(
    uint4::Native_vec_ a, uint2::Native_vec_ b, float4::Native_vec_ c)
{
    return cdna_tile<float>(a, b, c, [](MfmaWords x, MfmaWords y, float4::Native_vec_ z) {
        int64_t lhs = std::bit_cast<int64_t>(x), rhs = std::bit_cast<int64_t>(y);
        if constexpr (A5 && B5)
            return __builtin_amdgcn_mfma_f32_16x16x32_bf8_bf8(lhs, rhs, z, 0, 0, 0);
        else if constexpr (A5)
            return __builtin_amdgcn_mfma_f32_16x16x32_bf8_fp8(lhs, rhs, z, 0, 0, 0);
        else if constexpr (B5)
            return __builtin_amdgcn_mfma_f32_16x16x32_fp8_bf8(lhs, rhs, z, 0, 0, 0);
        else
            return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(lhs, rhs, z, 0, 0, 0);
    });
}

// gfx942 uses FNUZ with exponent bias one higher than PTX. Reject negative
// zero, special values and magnitudes beyond the finite FNUZ range.
template <bool E5>
__device__ static inline uint32_t to_fnuz(uint32_t word, bool &exact)
{
    constexpr unsigned step = E5 ? 4 : 8;
    uint32_t out = 0;
    for (unsigned shift = 0; shift < 32; shift += 8) {
        unsigned code = (word >> shift) & 255, mag = code & 127;
        exact &= code != 128 && mag < 128 - step;
        unsigned converted = mag < step ? 2 * mag : mag + step;
        out |= ((code & 128) | converted) << shift;
    }
    return out;
}
