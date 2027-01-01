#pragma once

// gfx942 and gfx950 share the 16x16x16 FP16 MFMA layout. These gathers
// intentionally span all 64 lanes, unlike CUDA's warp-local shuffles.
__device__ static inline uint32_t mfma_read(uint32_t word, unsigned lane)
{
    return uint32_t(__builtin_amdgcn_ds_bpermute(lane * 4, int32_t(word)));
}

__device__ static inline float4::Native_vec_ cdna_mma_f16(
    uint4::Native_vec_ a, uint2::Native_vec_ b, float4::Native_vec_ c)
{
    using Half4 = _Float16 __attribute__((ext_vector_type(4)));
    using Words = uint32_t __attribute__((ext_vector_type(2)));
    using Floats = float4::Native_vec_;
    unsigned lane = __lane_id();
    unsigned col = lane % 16;
    unsigned group = lane / 16;

    // Input fragment owns k=4*group..4*group+3. PTX packs pairs at
    // k=2*(lane%4) and k+8. Gather both halves before selecting a word.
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
    Floats acc;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned from = (col / 8) * 32 + ((4 * group + i) % 8) * 4 + (col % 8) / 2;
        uint32_t even = pair(std::bit_cast<uint32_t>(c.x), std::bit_cast<uint32_t>(c.z), from);
        uint32_t odd = pair(std::bit_cast<uint32_t>(c.y), std::bit_cast<uint32_t>(c.w), from);
        acc[i] = std::bit_cast<float>((col & 1) ? odd : even);
    }
    auto product = [&](unsigned base) {
        unsigned from = base + src;
        uint32_t x = pair(a.x, a.z, from);
        uint32_t y = pair(a.y, a.w, from);
        uint32_t z = pair(a.x, a.z, from + 1);
        uint32_t w = pair(a.y, a.w, from + 1);
        Words aw = {col < 8 ? x : y, col < 8 ? z : w};
        return __builtin_amdgcn_mfma_f32_16x16x16f16(
            std::bit_cast<Half4>(aw), std::bit_cast<Half4>(bw), acc, 0, 0, 0);
    };
    Floats d0 = product(0);
    Floats d1 = product(32);
    Floats d = col < 8 ? d0 : d1;
    Floats result;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned row = (lane % 32) / 4 + (j / 2) * 8;
        unsigned from = (row / 4) * 16 + (lane / 32) * 8 + (lane % 4) * 2 + j % 2;
        uint32_t bits = 0;
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t v = mfma_read(std::bit_cast<uint32_t>(d[i]), from);
            if (row % 4 == i) bits = v;
        }
        result[j] = std::bit_cast<float>(bits);
    }
    return result;
}
