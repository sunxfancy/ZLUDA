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

## 可选的原生 MFMA

完整 Wave64 使用两条 MFMA 指令处理两个 CUDA Warp。该路径会计算额外的交叉乘积并交换寄存器，实际性能需要实测。支持以下 mma.sync.aligned.row.col 组合。

| PTX 形状 | A 和 B | 累加 |
| --- | --- | --- |
| m16n8k16 | FP16 或 BF16，两者相同 | FP32 |
| m16n8k32 | 有符号 INT8 | INT32 |
| m16n8k32 | E4M3、E5M2 的四种组合 | FP32 |

gfx950 直接使用 PTX FP8 编码。gfx942 仅在整个波前的输入都能精确转换为 FNUZ 时才使用原生 FP8。负零、特殊值或超出范围的值会触发 FP16 展开和分组点积。未满波前时，FP8 也采用该回退路径，其他类型使用原有实现。浮点加法顺序可能不同，尚未验证逐位一致性。

CPU 测试对七种组合分别核对 256 个输出，同时穷举检查两种 FP8 的 FNUZ 转换。离线测试核对两代目标上的指令名称和数量。真机上请在前述驱动环境中运行 python3 tests/cdna/smoke.py --mfma，验证 32 和 64 个线程以及 E4M3 最大有限值 448。

```bash
cargo build --release -p compiler -p zluda --features ptx/cdna-mfma
clang++ -std=c++20 -O2 -pthread tests/cdna/mfma.cpp -o target/mfma-test
target/mfma-test
python3 tests/cdna/check.py . --mfma
```
