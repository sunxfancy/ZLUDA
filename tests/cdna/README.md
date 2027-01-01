# Experimental CDNA 3 and 4 support

[中文](README.cn.md)

On Linux, initialize ZLUDA submodules and Git LFS. In addition to the normal build prerequisites, install ROCm 7 HIP development files and LLVM tools with gfx942 and gfx950 support. Set ROCM_PATH, LLVM_BIN and OCML_BC if the defaults in ptx/lib/cdna.sh differ from your installation. Run from the repository root.

```bash
cargo build --release -p compiler -p zluda --features ptx/cdna
python3 tests/cdna/check_fp8.py .
python3 tests/cdna/check.py .
```

One build embeds normal and constrained FP helpers for each GPU. The driver uses the HIP target ID. The offline compiler accepts --arch=gfx942 or --arch=gfx950, including SRAM ECC and XNACK suffixes. Both paths share ptx/lib/wave64.h to partition a wave into two logical CUDA warps. The default build retains the existing RDNA helpers and rejects CDNA without the feature.

The FP8 test uses clang++ on CPU. The offline suite verifies assembly metadata and ELF generation for both CDNA targets and gfx1201. It reports two known diagnostics without failing the run, an unresolved foobar in extern_func and missing function pointer translation in func_ptr.

On a matching GPU with ROCm 7, test a 64-thread block using the local driver only for this process.

```bash
lib=$(mktemp -d)
ln -s "$PWD/target/release/libnvcuda.so" "$lib/libcuda.so.1"
LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" python3 tests/cdna/smoke.py
```

The smoke test checks lane IDs, ballots, shuffles and sums across both halves. Hardware correctness, divergent synchronization and sparse masks still require validation.

## Optional native FP16 MMA

The following build enables two 16x16x16 MFMA instructions for a full Wave64 executing PTX m16n8k16 row.col with FP32 accumulation. A partial wave uses the original fallback. The adapter computes unused cross-products and exchanges registers, so benchmark before using it for performance. The CPU model checks all 256 outputs against independent dot products. Rerun smoke.py as above to check 32 and 64 threads on hardware.

```bash
cargo build --release -p compiler -p zluda --features ptx/cdna-mfma
clang++ -std=c++20 -O2 -pthread tests/cdna/mfma.cpp -o target/mfma-test
target/mfma-test
python3 tests/cdna/check.py . --mfma
```
