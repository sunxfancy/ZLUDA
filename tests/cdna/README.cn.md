# CDNA 3 和 4 实验支持

[English](README.md)

在 Linux 下初始化 ZLUDA 子模块和 Git LFS。除常规构建依赖外，还需安装 ROCm 7 HIP 开发文件和支持 gfx942、gfx950 的 LLVM 工具。如果安装路径与 ptx/lib/cdna.sh 中的默认值不同，请设置 ROCM_PATH、LLVM_BIN 和 OCML_BC。在仓库根目录运行以下命令。

```bash
cargo build --release -p compiler -p zluda --features ptx/cdna
python3 tests/cdna/check_fp8.py .
python3 tests/cdna/check.py .
```

同一次构建为两种 GPU 分别嵌入普通和严格浮点辅助库。驱动根据 HIP 目标标识选择实现。离线编译器接受 --arch=gfx942 或 --arch=gfx950，支持 SRAM ECC 与 XNACK 后缀。两代共用 ptx/lib/wave64.h，将一个 Wave64 划分成两个逻辑 CUDA Warp。默认构建保留现有 RDNA 辅助库，未启用该功能时会拒绝 CDNA 目标。

FP8 测试使用 clang++ 在 CPU 上运行。离线测试检查两代 CDNA 及 gfx1201 的汇编元数据与 ELF 生成结果。测试会报告两项已知诊断，但不会因此返回失败。extern_func 缺少外部符号 foobar，func_ptr 尚未实现函数指针翻译。

在装有 ROCm 7 的对应 GPU 主机上，用以下命令测试 64 线程的线程块。本地驱动仅用于该测试进程。

```bash
lib=$(mktemp -d)
ln -s "$PWD/target/release/libnvcuda.so" "$lib/libcuda.so.1"
LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" python3 tests/cdna/smoke.py
```

真机测试分别检查两个半区的线程编号、投票、数据交换和求和。硬件计算正确性、分支发散后的同步和稀疏掩码仍需验证。

## 可选的原生 FP16 MMA

以下构建为完整 Wave64 上的 PTX m16n8k16 row.col 启用两条 16x16x16 MFMA 指令，使用 FP32 累加。未满的波前沿用原有实现。该路径会计算额外的交叉乘积并交换寄存器，实际性能需要实测。CPU 模型用独立点积核对全部 256 个输出。按上文重新运行 smoke.py 可在真机检查 32 和 64 线程两种情况。

```bash
cargo build --release -p compiler -p zluda --features ptx/cdna-mfma
clang++ -std=c++20 -O2 -pthread tests/cdna/mfma.cpp -o target/mfma-test
target/mfma-test
python3 tests/cdna/check.py . --mfma
```
