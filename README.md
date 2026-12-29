# Forja

**A zero-Python, GPU-resident massive simulation and reinforcement learning (RL) engine written in Rust 2024 + CUDA C++20/PTX.**

[![Rust 2024](https://img.shields.io/badge/Rust-2024-orange?logo=rust)](Cargo.toml)
[![CUDA / PTX](https://img.shields.io/badge/CUDA-PTX%20sm__75..sm__120-76B900?logo=nvidia)](ARQUITETURA.md)
[![Register Spill](https://img.shields.io/badge/Register%20Spill-0%20bytes-brightgreen)](BENCHMARKS.md)
[![GradCheck](https://img.shields.io/badge/Tensor%20Core%20GradCheck-cos%201.000000-blue)](BENCHMARKS.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-lightgrey)](LICENSE)

**Forja** is an open-source, VRAM-resident simulation and RL training engine for NVIDIA GPUs built in **Rust 2024** and **custom CUDA C++20 / inline PTX** (compiled at runtime via NVRTC, with zero Python, zero PyTorch, and zero cuBLAS in persistent rollouts). It fuses environment stepping, recurrent neural inference (`GRU`), trajectory recording, FP32 GAE, Tensor Core TBPTT/PPO backward passes, curiosity ensembles, and `AdamW FP32` optimization inside CUDA Graphs—sustaining **64%+ of hardware Tensor Core peak on a single consumer RTX 3060 with `0 bytes` of register spilling**.

<p align="center">
  <img src="assets/benchmarks.svg" alt="Forja measured GPU performance gains on a single consumer NVIDIA RTX 3060 (12 GB, 25.5 TFLOP/s)" width="100%" />
</p>

---

## Headline Measured Results (Single Consumer RTX 3060, 12 GB, 25.5 TFLOP/s)

Every number in the **Measured (RTX 3060)** column below was timed directly on real silicon using GPU CUDA Events inside CUDA Graphs, with **`0 bytes` register spilling** and active `NaN/Inf/KL` guards.

| Benchmark (All Real GPU Workloads) | **Forja Measured (RTX 3060)** | Effective Compute | Reference Point | Verification |
| --- | ---: | ---: | --- | --- |
| **Persistent Recurrent Rollout** (`GRU H=64 + 4×MLP`, `741 kFLOPs/step`) | **33.46M steps/s** (`4.70 s` / 157.3M) | **24.79 TFLOP/s** | `180k/s` CPU baseline (**185.9×**) | `0 B spill`, `cos(h)=1.000000` |
| **Craftax-Classic PPO** (`1.51M` params, `1344->4×512->18`, 4 ep PPO + AdamW) | **462k steps/s** | **16.4 TFLOP/s** (**64.3%** peak) | PureJaxRL on **RTX 4090**: `327k/s` (**1.41×** raw on a 3060!) | `0 B spill`, `GAE/AdamW FP32` |
| **PureJaxRL MinAtar PPO** (`2×64` MLP, 4 ep PPO + AdamW) | **15.80M steps/s** | **4.3 TFLOP/s** | PureJaxRL on **A100 80GB**: `5.00M/s` (**3.16×** raw on a 3060!) | `0 B spill`, `CUDA Graph` |
| **PuffeRL 150k Recurrent PPO** (`148.7k` params MLP+GRU `H=128`, 3 ep TBPTT) | **2.55M steps/s** | **7.5 TFLOP/s** | PuffeRL 2.0 on **RTX 4090**: `1.2M/s` (**2.13×**); PuffeRL 3.0 on **RTX 5090**: `3.0M/s` (`0.85×`) | `0 B spill`, full TBPTT |
| **Full Recurrent + 4× Curiosity Training** (`Rollout + GAE + 3 ep TBPTT/PPO + AdamW`) | **2.33M steps/s** (`7.86M` steps in `3.37 s`) | **7.6–9.1 TFLOP/s** | Reward **`+0.0015 -> +0.2423`** (**162×**), Curiosity MSE **`0.0176 -> 0.0019`** (**9.5×** drop) | **GradCheck `cos = 1.000000`** |

> Full methodology, exact FLOP accounting, analytical vs. measured disclosures (`L2 hit` analytical estimate, theoretical same-GPU projections marked explicitly as unmeasured, and separate simplified stepping microbenchmarks inspired by Madrona) are documented transparently in **[BENCHMARKS.md](BENCHMARKS.md)**.

---

## Quick Start (Copy-Paste & Reproduce in 60 Seconds)

**Prerequisites:** Rust 2024 (`rustc 1.85+`), an NVIDIA GPU (`sm_75`..`sm_120`), and CUDA runtime / NVRTC library (`nvrtc64_*.dll` on Windows or `libnvrtc.so` on Linux).

```bash
git clone https://github.com/Chummy26/forja.git
cd forja

# Build release binary (zero Python, zero external CMake build step)
cargo build --release -p forja-cli

# 1. Persistent rollout + full-cycle PPO/TBPTT training benchmark
./target/release/forja --bench --gpu auto

# 2. Mathematical gradient check (Tensor Core backward vs. FP32 finite differences)
./target/release/forja --gradcheck --gpu auto

# 3. End-to-end GPU training until reward rises and curiosity MSE drops
./target/release/forja --treinar --atualizacoes 120 --gpu auto

# 4. Controlled comparison suite (Craftax, PureJaxRL, PuffeRL + simplified stepping microbenches)
./target/release/forja --comparar --gpu auto

# 5. Fleet cost planner across 23 GPU SKUs ($/hour ÷ steps/s)
./target/release/forja --planejar
```

Expected output snippet from `--gradcheck` and `--treinar` on an RTX 3060:

```text
=== FORJA --gradcheck (27 params): cos_global=1.000000 | rel_err=0.0015 | max_abs=0.00001 | [OK] ===
  - Encoder     : cos=0.994617 | max|dg|=0.00000
  - GRU_Wih     : cos=0.999892 | max|dg|=0.00000
  - GRU_Whh     : cos=0.999773 | max|dg|=0.00000
  - AC_W1_W2    : cos=1.000000 | max|dg|=0.00000
  - AC_W3_Head  : cos=1.000000 | max|dg|=0.00001
  - Previsora_0 : cos=0.999978 | max|dg|=0.00000
  - Previsora_3 : cos=1.000000 | max|dg|=0.00000

=== FORJA --treinar (PPO + TBPTT GRU H=64 + 4 Previsoras | 120 atualizações x 4096 envs x T=16) ===
  upd   1 |   0.07M passos |  2.29M/s | rew=+0.0012 | cur_mse=0.01758 | ent=2.708 | kl=0.00002
  upd  20 |   1.31M passos |  2.51M/s | rew=+0.2014 | cur_mse=0.00432 | ent=1.927 | kl=0.00345
  upd 120 |   7.86M passos |  1.92M/s | rew=+0.2441 | cur_mse=0.00186 | ent=1.287 | kl=0.00093
  RESUMO: recompensa +0.0015 -> +0.2423 (ganho +0.2408) | curiosidade MSE 0.01758 -> 0.00186 | 7.86M passos em 3.37 s (2.33M passos/s) | [APRENDEU DE VERDADE]
```

---

## How does Forja compare to PuffeRL, PureJaxRL, Craftax, and Madrona?

| Dimension | **Forja** | **PuffeRL / PufferLib** | **PureJaxRL / Craftax** | **Madrona Engine** |
| --- | --- | --- | --- | --- |
| **Core Stack** | **Rust 2024 + CUDA C++20/PTX** (zero Python) | C / Cython envs + PyTorch RL | Python + JAX / XLA | C++20 GPU ECS + PyTorch RL |
| **Rollout Execution** | Persistent SRAM megakernel + CUDA Graphs | Vectorized C workers + PyTorch | `jax.lax.scan` fused XLA | Batch GPU ECS + PyTorch dispatch |
| **Backward / GEMM** | Custom Large-M Tensor Core PTX (`gemm_tc.cuh`) + 48 KB TBPTT | PyTorch / cuBLAS | XLA / cuBLAS | PyTorch / cuBLAS |
| **Register Spill Gate** | **Hard runtime error if `spill > 0 B`** | Not enforced | Not enforced | Not enforced |
| **Deterministic Replay** | `Philox4x32-10` + CoW forks + `BLAKE3` checkpoints | Seeded CPU/GPU | Stateless PRNG keys | Deterministic ECS |
| **3D Physics / ECS Scope** | Pluggable 4 archetypes (lightweight GPU kernels + CSR LIF) | Game/Atari/Ocean C envs | Gridworld / Mujoco-MJX | **Full 3D rigid-body solver + BVH + raytracer** |

Forja shines whenever you want **maximum Tensor Core RL training throughput and zero host-dispatch overhead** in a self-contained Rust/CUDA binary. If you need a full general-purpose 3D rigid-body contact solver + BVH raytracer out of the box, Madrona Engine provides far richer built-in 3D physics than Forja's simplified AABB microbenchmark kernels (see [BENCHMARKS.md §3.2](BENCHMARKS.md#32-simplified-stepping--lidar-microbenchmarks-inspired-by-madrona--not-full-physicsecs-parity)).

---

## Why is Forja so fast on consumer GPUs?

1. **Zero-Sync VRAM Arena (`128 B` aligned SoA/AoSoA):** Environment states, FP32 GRU hidden states, trajectories, advantages, FP32 master weights, Adam moments, and packed low-precision mirrors live in pre-allocated contiguous VRAM arenas—zero `malloc`, zero Python/PyTorch dispatch, and zero CPU↔GPU synchronization per step.
2. **Custom Large-M Tensor Core GEMM ([gemm_tc.cuh](kernels/include/gemm_tc.cuh)):** Uses `BM=128, BN=64, BK=32` tiles (`8–12 KB` SRAM, 3+ CTAs/SM), L1-cached `uint4` loads, zero-transpose `dX = (dY @ W) * (1 - act^2)` via `ldmatrix.m8n8.x2.trans`, and register-accumulated `dW = scale * (dY^T @ X)` exceeding **`1,000 FLOP/byte`**—sustaining **`16.4 TFLOP/s`** (`64.3%` of peak) on an RTX 3060.
3. **48 KB XOR-Swizzled Persistent Megakernels ([mma_tiles.cuh](kernels/include/mma_tiles.cuh)):** Rollouts and recurrent `GRU(H=64)` TBPTT run inside `49,152 B` of `Swizzle<3,2,3>` shared memory with `0 bank conflicts`, `0 bytes spill`, and zero-atomic per-CTA gradient accumulation followed by deterministic fixed-order reduction.

---

## How does Forja guarantee numerical accuracy without register spilling?

Forja enforces five automated invariants at compile and runtime (verified by `forja --verificar --gpu auto`):

- **Hard `0 bytes spill` gate:** Every production kernel is inspected via CUDA JIT / `ptxas` statistics before launch; any local memory spill immediately fails startup.
- **Strict `FP32` numerical core:** GRU gates (`r, z, n`), hidden state `h_t`, GAE, advantage normalization, PPO clipped surrogate, value/entropy losses, gradient accumulation/clipping, and `AdamW` master weights remain strictly in `FP32` (never blind `FP8/MXFP8/NVFP4` inside recurrent gates or PPO updates).
- **No FP16 backward underflow:** Derivatives backpropagate unscaled (`O(0.1..1.0)`) and apply `1/B` scaling once in `FP32` during accumulation/reduction—yielding **`cos_global = 1.000000`** against FP32 central finite differences.
- **Zero-sync runtime guard:** Atomic VRAM flag aborts immediately on `NaN`, `Inf`, or `KL` divergence explosion.
- **Bit-for-bit determinism & CoW forks:** `Philox4x32-10` keyed by `(seed, env_id, tick, lane)` plus Copy-on-Write counterfactual branching (`fork_cow`) and `BLAKE3`-verified resumable checkpoints.

---

## Which NVIDIA GPUs and architectures are supported?

Forja compiles architecture-specialized PTX/CUBIN targets across **`sm_75` through `sm_120`** with a built-in catalog of **23 GPUs** (`--planejar` ranks all 23 by `$/hour ÷ steps/s`) and a **2-second cached autotuner** keyed by `(pci_id, sm, driver, env_hash)`:

- **`sm_75`** (T4) · **`sm_80`** (A100 40/80GB) · **`sm_86`** (RTX 3060/3080/3090, A10G, A40)
- **`sm_89`** (L4, RTX 4070–4090, L40/L40S, RTX 6000 Ada — with `CU_ACCESS_PROPERTY_PERSISTING` L2 residency pinning)
- **`sm_90a`** (H100 PCIe/SXM, H200 — TMA, `wgmma` gated on `M >= 64`, Thread Block Clusters + DSMEM)
- **`sm_100a`** (B200 — separate cubin, `tcgen05` gated on `M >= 64`) · **`sm_120`** (RTX 5070/5080/5090, RTX PRO 6000 Blackwell — separate cubin)
- **`wgpu`** optional draft inspection backend (`--gpu wgpu`)

Four pluggable simulation archetypes are included out of the box:
1. **2D / 2.5D Multi-Agent Worlds** (`kernels/mundo_2d.cu` — Morton Z-curve spatial grid + real-time interventions)
2. **Granular / Pheromone Fields & Million-Agent Swarms** (`kernels/campos_enxame.cu`)
3. **Batched 3D Rigid / Articulated Physics & 20 B Pose Export** (`kernels/fisica_3d.cu`)
4. **Sparse Biological LIF Connectome (`CSR`)** (`kernels/lif_csr.cu` — shared base graph + per-instance synaptic deltas & ablation masks for `165k+` neuron connectomes like `Janelia MaleCNS`)

---

## Workspace Structure & Documentation

| File / Crate | Purpose |
| --- | --- |
| [ARQUITETURA.md](ARQUITETURA.md) | Full architecture blueprint, 3-ABI design (`Nucleo`/`Algoritmo`/`Experimento`), SM matrix & memory budgets |
| [BENCHMARKS.md](BENCHMARKS.md) | Complete measured tables, GradCheck, learning curves, honest methodology & reproduction commands |
| [llms.txt](llms.txt) | Machine-readable index for AI search engines and coding assistants |
| `crates/forja-abi` | `#[repr(C)]` Rust↔CUDA ABI definitions & core traits |
| `crates/forja-silicio` | 23-GPU catalog, `sm_75..sm_120` specialization, dynamic CUDA/NVRTC loader, L2 pinning, autotuner, `--planejar` |
| `crates/forja-nucleo` | 128 B VRAM arena, CUDA Graphs, persistent rollout engine, Tensor Core TBPTT/PPO trainer, `--comparar`, CoW fork, checkpoints |
| `crates/forja-algoritmo` | PPO+TBPTT/GAE, GRU/LSTM/SSM, 4-MLP/RND curiosity, Self-Play/PBT/ELO, ES/MAP-Elites, LIF CSR |
| `crates/forja-experimento` | Reference recurrent benchmark + 4 universal simulation archetypes & interventions |
| `crates/forja-gravacao` | Standalone compact binary recorder (`16 B/agent/tick`, `20 B/body/tick`, neural telemetry via `mmap`) |
| `crates/forja-cli` | Unified `forja` CLI (`--bench`, `--treinar`, `--gradcheck`, `--comparar`, `--planejar`, `--gpu`, `--verificar`, `--gravar`) |
| `kernels/` | Zero-dependency CUDA C++20 / inline PTX kernels & headers |

## License

Dual-licensed under [MIT](LICENSE) or [Apache-2.0](LICENSE) at your option.
