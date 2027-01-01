#pragma once

// Included inside the PTX helper library's extern "C" block.
#if defined(__gfx942__)
    void FUNC(gfx942_marker)() {}
#elif defined(__gfx950__)
    void FUNC(gfx950_marker)() {}
#else
#error Unsupported Wave64 target
#endif

extern "C++" {
    // Two CUDA warps share a physical wave. Bit 5 selects the caller's half.
    __device__ static inline uint32_t warp_mask(uint64_t bits)
    {
        return uint32_t(bits >> (__lane_id() & 32u));
    }

    __device__ static inline int32_t warp_permute(int32_t byte_index, int32_t value)
    {
        int32_t base = int32_t((__lane_id() & 32u) << 2);
        return __builtin_amdgcn_ds_bpermute(base | (byte_index & 124), value);
    }

    enum class WarpOp { add, min, max };

    template <typename T>
    __device__ static inline T warp_reduce(T src, uint32_t active, WarpOp op)
    {
        // Keep all participants in each permutation, even for sparse masks.
        T result = 0;
        bool first = true;
        for (int i = 0; i < 32; ++i) {
            T other = T(warp_permute(i * 4, int32_t(src)));
            if (!(active & (1u << i))) continue;
            if (first) result = other;
            else if (op == WarpOp::add) result = T(uint32_t(result) + uint32_t(other));
            else if (op == WarpOp::min) result = result < other ? result : other;
            else result = result > other ? result : other;
            first = false;
        }
        return result;
    }
}
