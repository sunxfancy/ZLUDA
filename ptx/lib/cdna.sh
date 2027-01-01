#!/usr/bin/env bash
set -euo pipefail
rocm=${ROCM_PATH:-/opt/rocm}
bin=${LLVM_BIN:-$rocm/llvm/bin}
ocml=${OCML_BC:-$rocm/amdgcn/bitcode/ocml.bc}
for mode in gfx942 gfx942_strict gfx950 gfx950_strict; do
    arch=${mode%_strict}
    fp=()
    if [[ -n ${CARGO_FEATURE_CDNA_MFMA:-} ]]; then
        fp+=(-DZLUDA_CDNA_MFMA)
    fi
    if [[ $mode == *_strict ]]; then
        fp+=(-ffp-model=strict -ffp-exception-behavior=ignore)
    fi
    "$bin/clang" --rocm-path="$rocm" -std=c++20 -x hip --offload-device-only \
        --offload-arch="$arch" -nogpulib -DHIP_ENABLE_WARP_SYNC_BUILTINS -DZLUDA_WAVE64 \
        -Xclang -fdenormal-fp-math=dynamic "${fp[@]}" -O3 -S -emit-llvm \
        -Xclang -mlink-bitcode-file -Xclang "$ocml" lib/zluda_ptx_impl.cpp -o - |
        sed -E '/@llvm.used|wchar_size|llvm.module.flags|__hip_cuid/d
            s/optnone//g
            s/define hidden/define linkonce_odr/g
            s/"target-(cpu|features)"="[^"]+"//g' |
        "$bin/llvm-as" - -o "$OUT_DIR/$mode.bc"
done
