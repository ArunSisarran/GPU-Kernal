# GPU Kernel Project Plan

Goal: learn low-level CUDA for inference engineering by writing kernels for an RTX 3060 and benchmarking them against established implementations (cuBLAS, PyTorch).

## Hardware target: RTX 3060

| Spec | Value | Why it matters |
|---|---|---|
| Architecture | Ampere GA106, `sm_86` | compile with `-arch=sm_86` |
| SMs | 28 | grid sizing / occupancy |
| Memory | 12 GB GDDR6, ~360 GB/s | roofline for memory-bound kernels (RMSNorm, softmax, GEMV) |
| FP32 peak | ~12.7 TFLOPS | roofline for SGEMM |
| L2 cache | 3 MB | flush it between runs for memory-bound benchmarks |
| Shared mem | 48 KB/block default, up to ~99 KB opt-in | tile sizes |

These numbers are from memory. Confirm them with `nvidia-smi` and the CUDA `deviceQuery` sample once the toolkit is installed.

## Environment setup (Arch Linux desktop)

1. Driver and toolkit: `sudo pacman -S nvidia cuda` (use `nvidia-open` instead if your driver setup already uses it).
   - The toolkit installs to `/opt/cuda`. Add `/opt/cuda/bin` to `PATH` (or source `/etc/profile.d/cuda.sh`).
   - Arch's `cuda` package pins a compatible GCC (e.g. `gcc13`) and sets `NVCC_CCBIN`. If `nvcc` complains about an unsupported compiler, that's the cause.
2. Profiler: install Nsight Compute (`ncu`). Check whether it ships with `cuda` or as a separate package (`pacman -Ss nsight`).
   - `ncu` needs GPU performance counters. Either run it with `sudo`, or add `options nvidia NVreg_RestrictProfilingToAdminUsers=0` to `/etc/modprobe.d/nvidia.conf` and reboot.
3. PyTorch for baselines: install it with pip in a venv (`python -m venv .venv && pip install torch`). Check that `torch.cuda.is_available()` returns `True`.
4. Sanity check: `nvcc --version`, `nvidia-smi`, then compile and run a hello-world kernel.

Workflow: write code on the Mac and build and run on the desktop through VS Code Remote-SSH, or push and pull with git.

## Project layout

```
kernels/      one .cu file per kernel version
bench.cu      benchmark harness: correctness check + timing vs cuBLAS
Makefile      nvcc -O3 -arch=sm_86
results/      CSVs and charts per kernel version
```

Keep it this small until it hurts.

## Phase 1: SGEMM vs cuBLAS (main project)

Build one version per step and benchmark each against `cublasSgemm`. Expect to lose to cuBLAS: 70-90% of its speed is a strong result.

- [ ] 1. Naive: one thread per output element
- [ ] 2. Global memory coalescing
- [ ] 3. Shared-memory tiling
- [ ] 4. 1D register blocking (each thread computes several outputs)
- [ ] 5. 2D register blocking
- [ ] 6. Vectorized `float4` loads and avoiding shared-memory bank conflicts
- [ ] 7. Warp tiling
- [ ] 8. Stretch: FP16 on tensor cores (WMMA, then `mma.sync`) vs cuBLAS half-precision GEMM (`cublasGemmEx`)

For each step, record GFLOPS, % of cuBLAS, and one `ncu` finding that explains the gain.

## Phase 2: Fused RMSNorm or softmax vs PyTorch

These kernels are limited by memory bandwidth. Fusing them into one kernel can beat PyTorch's default (eager) mode. Measure against `torch.nn.functional` and report GB/s as a % of the ~360 GB/s peak.

- [ ] Warp-level reductions with `__shfl_xor_sync`
- [ ] One block per row, then handle long rows that don't fit in one block
- [ ] Online softmax (single pass)
- [ ] Optional: also compare against `torch.compile`, which is a harder baseline

## Phase 3 (capstone): int4-weight GEMV for decode

Token-by-token generation is dominated by matrix-vector multiplies limited by memory bandwidth. Write a kernel with int4 weights and FP16 activations (W4A16) that unpacks weights in registers. Compare against an FP16 PyTorch GEMV and, if possible, llama.cpp kernels.

## Benchmarking rules

1. Check correctness first: compare against the reference output with a tolerance (e.g. relative error < 1e-3 for FP32). A fast wrong kernel counts as 0.
2. Run warmup iterations before timing.
3. Time with `cudaEventRecord` over many iterations and report the median, not the mean.
4. Report throughput (GFLOPS or GB/s) and % of the baseline, not just milliseconds.
5. Test a range of sizes: powers of two (256 to 4096) plus odd sizes (e.g. 1000, 1023) to exercise edge handling.
6. For memory-bound kernels, flush the L2 between runs (write a buffer larger than 3 MB).
7. Keep the machine quiet: close other GPU apps. A display attached to the 3060 adds noise. Watch for thermal throttling with `nvidia-smi -q -d CLOCK`.
8. Use `ncu` to find out *why* a kernel is fast or slow (memory throughput, occupancy, stalls), not just that it is.

## Resources

- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance". Its steps are close to Phase 1.
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj), the PMPP book
- GPU MODE lectures and Discord
- NVIDIA CUDA C++ Programming Guide and Best Practices Guide
- Next steps: Triton, the FlashAttention papers (1-3), CUTLASS/CuTe
