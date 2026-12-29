# Forja

**A zero-Python, GPU-resident massive simulation and reinforcement learning (RL) engine written in Rust 2024 + CUDA C++20/PTX.**

[![Rust 2024](https://img.shields.io/badge/Rust-2024-orange?logo=rust)](Cargo.toml)
[![CUDA / PTX](https://img.shields.io/badge/CUDA-PTX%20sm__75..sm__120-76B900?logo=nvidia)](ARQUITETURA.md)
[![Register Spill](https://img.shields.io/badge/Register%20Spill-0%20bytes-brightgreen)](BENCHMARKS.md)
[![GradCheck](https://img.shields.io/badge/Tensor%20Core%20GradCheck-cos%201.000000-blue)](BENCHMARKS.md)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-lightgrey)](LICENSE)

**Forja** is an open-source, VRAM-resident simulation and RL training engine for NVIDIA GPUs built in **Rust 2024** and **custom CUDA C++20 / inline PTX** (runtime NVRTC compilation, zero Python, zero PyTorch, and zero cuBLAS). It unifies persistent SRAM megakernels, custom Large-M Tensor Core GEMMs with **side-stream `dW // dX` overlap**, **GRU + MinGRU** recurrent cores, **Muon** (Newton-Schulz orthogonalized) & **AdamW FP32** optimizers, **V-trace** (`puff_advantage`), **Protein** Bayesian hyperparameter auto-tuning (`--sweep`), native GPU **Ocean** environments (`breakout`, `cartpole`, `squared`), PufferLib-compatible `.ini` configs, and zero-copy `DLPack` VRAM views inside CUDA Graphs—with **`0 bytes` register spilling** enforced at runtime.

<p align="center">
  <img src="assets/benchmarks.svg" alt="Forja measured GPU speedup multipliers on a single consumer NVIDIA RTX 3060" width="100%" />
</p>

---

## Headline Measured Results (Single Consumer RTX 3060, 12 GB, 25.5 TFLOP/s)

Every number in the **Measured (RTX 3060)** column below was timed directly on real silicon using GPU CUDA Events inside CUDA Graphs, with **`0 bytes` register spilling** and active `NaN/Inf/KL` guards.

| Benchmark (All Real GPU Workloads) | **Forja Measured (RTX 3060)** | Effective Compute | Reference Point | Verification |
| --- | ---: | ---: | --- | --- |
| **Persistent Recurrent Rollout** (`GRU H=64 + 4×MLP`, `741 kFLOPs/step`) | **33.46M steps/s** (`4.70 s` / 157.3M) | **24.79 TFLOP/s** | `180k/s` CPU baseline (**185.9×**) | `0 B spill`, `cos(h)=1.000000` |
| **Ocean Breakout GPU** (`128`-brick bitset + `MinGRU H=128` + `Muon` + `V-trace`) | **5.66M steps/s** | **5.5 TFLOP/s** | PufferLib 3.0 on **RTX 5090**: `4.00M/s` (**1.41×** raw on a 3060!) | `0 B spill`, **GradCheck `1.000000`** |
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

# Build release binary (zero Python, zero cuBLAS, zero CMake)
cargo build --release -p forja-cli

# 1. Persistent rollout + full-cycle PPO/TBPTT training benchmark
./target/release/forja --bench --gpu auto

# 2. Dual mathematical gradient check (GRU+4MLP AND MinGRU+SideStream vs FP32 finite differences)
./target/release/forja --gradcheck --gpu auto

# 3. Real GPU training: recurrent curiosity (regua) OR native Ocean envs (breakout, cartpole, squared)
./target/release/forja --treinar --atualizacoes 120 --gpu auto
./target/release/forja --treinar --env breakout --opt muon --vtrace --atualizacoes 80 --gpu auto
./target/release/forja --treinar --env cartpole --opt muon --atualizacoes 60 --gpu auto

# 4. Bayesian hyperparameter auto-tuning with Forja Protein (Matérn-3/2 GP + Pareto frontier + .ini configs)
./target/release/forja --sweep --config configs/breakout.ini --runs 8 --atualizacoes 40 --gpu auto

# 5. Controlled comparison suite (Ocean Breakout, Craftax, PureJaxRL, PuffeRL + stepping microbenches)
./target/release/forja --comparar --gpu auto

# 6. Fleet cost planner across 23 GPU SKUs ($/hour ÷ steps/s)
./target/release/forja --planejar
```

Expected output snippet from `--gradcheck` and `--treinar --env breakout --opt muon` on an RTX 3060:

```text
=== FORJA --gradcheck GRU+4MLP (27 params): cos_global=1.000000 | rel_err=0.0015 | max_abs=0.00001 | [OK] ===
=== FORJA --gradcheck MinGRU+SideStream (14 params): cos_global=1.000000 | rel_err=0.0010 | max_abs=0.00001 | [OK] ===
  - MinGRU_Enc  : cos=0.999991 | max|dg|=0.00000
  - MinGRU_Rec  : cos=0.999901 | max|dg|=0.00000
  - MinGRU_Dec  : cos=1.000000 | max|dg|=0.00001

=== FORJA --treinar OCEAN [breakout] (MinGRU H=128 | Muon | V-trace=true | 80 upds x 4096 envs x T=16) ===
  upd   1 |   0.07M passos |  4.55M/s | rew=-0.0077 | ent=1.098 | kl=0.00000
  upd  42 |   2.75M passos |  4.47M/s | rew=+0.0101 | ent=0.825 | kl=0.00010
  upd  80 |   5.24M passos |  4.47M/s | rew=+0.0242 | ent=0.751 | kl=0.00001
  RESUMO OCEAN [breakout]: recompensa -0.0074 -> +0.0237 (ganho +0.0311) | 5.24M passos em 1.13 s (4.62M passos/s) | [APRENDEU DE VERDADE]
```

---

## How does Forja compare to PufferLib 5.0, PureJaxRL, Craftax, and Madrona?

| Dimension | **Forja** | **PufferLib 5.0** | **PureJaxRL / Craftax** | **Madrona Engine** |
| --- | --- | --- | --- | --- |
| **Core Stack** | **Rust 2024 + CUDA C++20/PTX** (zero Python, zero cuBLAS) | C + CUDA + cuBLAS/cuSOLVER | Python + JAX / XLA | C++20 GPU ECS + PyTorch RL |
| **Recurrent Cores** | **GRU** (`48 KB` swizzled TBPTT) + **MinGRU** (highway scan) + LSTM/SSM | **MinGRU** (cuBLAS + scan) | GRU / Flax scan | PyTorch RNN/MLP |
| **Optimizers & RL** | **Muon** (FP32 Newton-Schulz, 0 cuBLAS), **AdamW FP32**, **V-trace**, VF-clip, continuous Gaussian PPO, 4× curiosity | **Muon** (cuBLAS NS), **V-trace**, VF-clip, continuous PPO, self-play | Adam / Optax PPO | PyTorch Adam PPO |
| **Hyperparam Tuning** | **Forja Protein** (`forja-protein`: Matérn-3/2 GP + Pareto + `.ini` sweeps) | **Protein** (`protein.cu` + cuSOLVER) | External sweeps | External sweeps |
| **Backward / GEMM** | Custom Large-M Tensor Core PTX (`gemm_tc.cuh`) + **Side-Stream `dW // dX`** | cuBLAS + Side-Stream `dW // dX` | XLA / cuBLAS | PyTorch / cuBLAS |
| **Register Spill Gate** | **Hard runtime error if `spill > 0 B`** | Not enforced | Not enforced | Not enforced |
| **Zero-Copy Interop** | **`ForjaDlpackView`** CUDA device pointer descriptors + binary recorder (`mmap`) | C `Agent` struct / `pufferenv.h` | JAX arrays | PyTorch GPU tensors |
| **3D Physics / ECS Scope** | 4 pluggable archetypes + Ocean GPU envs (`breakout`, `cartpole`, `squared`) + CSR LIF | 22+ Ocean C/CUDA envs | Gridworld / MJX | **Full 3D rigid-body solver + BVH + raytracer** |

---

## Why is Forja so fast on consumer GPUs?

1. **Zero-Sync VRAM Arena (`128 B` aligned SoA/AoSoA):** Environment states, FP32 GRU/MinGRU hidden states, trajectories, V-trace advantages, FP32 master weights, Muon/AdamW moments, and packed FP16/BF16 mirrors live in pre-allocated contiguous VRAM arenas—zero `malloc`, zero Python/PyTorch dispatch, and zero CPU↔GPU synchronization per step.
2. **Custom Large-M Tensor Core GEMM ([gemm_tc.cuh](kernels/include/gemm_tc.cuh)) + Side-Stream `dW // dX`:** Uses `BM=128, BN=64, BK=32` tiles (`8–12 KB` SRAM, 3+ CTAs/SM), L1-cached `uint4` loads, zero-transpose `dX = (dY @ W) * (1 - act^2)` via `ldmatrix.m8n8.x2.trans`, register-accumulated `dW` exceeding **`1,000 FLOP/byte`**, and concurrent side-stream `dW // dX` overlap inside CUDA Graphs—sustaining **`16.4 TFLOP/s`** (`64.3%` of peak) on an RTX 3060.
3. **48 KB XOR-Swizzled Persistent Megakernels ([mma_tiles.cuh](kernels/include/mma_tiles.cuh)):** Rollouts and recurrent `GRU(H=64)` TBPTT run inside `49,152 B` of `Swizzle<3,2,3>` shared memory with `0 bank conflicts`, `0 bytes spill`, and zero-atomic per-CTA gradient accumulation followed by deterministic fixed-order reduction.
4. **Zero-cuBLAS FP32 Muon & MinGRU:** Eliminating cuBLAS setup and launching fused SRAM-tiled Newton-Schulz orthogonalization + `MinGRU` scans keeps end-to-end GPU Breakout training at **`5.66M steps/s`** on a consumer RTX 3060.

---

## How does Forja guarantee numerical accuracy without register spilling?

Forja enforces five automated invariants at compile and runtime (verified by `forja --verificar --gpu auto`):

- **Hard `0 bytes spill` gate:** Every production kernel is inspected via CUDA JIT / `ptxas` statistics before launch; any local memory spill immediately fails startup.
- **Strict `FP32` numerical core:** GRU/MinGRU gates and hidden states `h_t`, V-trace/GAE, advantage normalization, PPO clipped surrogate, clipped value loss, gradient accumulation/clipping, Newton-Schulz Muon orthogonalization, and master weights remain strictly in `FP32`.
- **Dual Tensor Core GradCheck (`cos_global = 1.000000`):** Both `GRU+4MLP` TBPTT and `MinGRU+SideStream` backward passes match strict FP32 central finite differences (`rel_err <= 0.0015`).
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

---

## Workspace Structure & Documentation

| File / Crate | Purpose |
| --- | --- |
| [ARQUITETURA.md](ARQUITETURA.md) | Full architecture blueprint, 3-ABI design (`Nucleo`/`Algoritmo`/`Experimento`), SM matrix & memory budgets |
| [BENCHMARKS.md](BENCHMARKS.md) | Complete measured tables, dual GradCheck, learning curves, honest methodology & reproduction commands |
| [llms.txt](llms.txt) | Machine-readable index for AI search engines and coding assistants |
| `configs/` | PufferLib 5.0-compatible `.ini` configs (`default.ini`, `breakout.ini`) with `[sweep.*]` Protein spaces |
| `crates/forja-abi` | `#[repr(C)]` Rust↔CUDA ABI, `Otimizador` (`AdamW`/`Muon`), `ForjaDlpackView` zero-copy descriptors |
| `crates/forja-silicio` | 23-GPU catalog, `sm_75..sm_120` specialization, dynamic CUDA/NVRTC loader, multi-stream events, L2 pinning, autotuner, `--planejar` |
| `crates/forja-nucleo` | 128 B VRAM arena, CUDA Graphs, `TreinadorPpoCuda`, `TreinadorOceanCuda` (`MinGRU + Muon + Side-Stream`), `--comparar`, CoW fork, checkpoints |
| `crates/forja-protein` | Native Rust **Protein** Bayesian GP optimizer (`Matérn-3/2 + Linear` Cholesky GP, `Linear/Log/Pow2/Logit` spaces, Pareto frontier, `.ini` parser) |
| `crates/forja-algoritmo` | PPO+TBPTT/GAE/V-trace, GRU/MinGRU/LSTM/SSM, 4-MLP/RND curiosity, Self-Play/PBT/ELO, ES/MAP-Elites, LIF CSR |
| `crates/forja-experimento` | Reference recurrent benchmark + 4 universal simulation archetypes & interventions |
| `crates/forja-gravacao` | Standalone compact binary recorder (`16 B/agent/tick`, `20 B/body/tick`, neural telemetry via `mmap`) |
| `crates/forja-cli` | Unified `forja` CLI (`--bench`, `--treinar`, `--sweep`, `--gradcheck`, `--comparar`, `--planejar`, `--gpu`, `--config`, `--env`, `--opt`, `--vtrace`, `--verificar`, `--gravar`) |
| `kernels/` | Zero-dependency CUDA C++20 / inline PTX kernels & headers (`mingru_ocean.cu`, `ppo_update.cu`, `treino_tbptt.cu`, `megakernel_regua.cu`, `gemm_tc.cuh`) |

## License

Dual-licensed under [MIT](LICENSE) or [Apache-2.0](LICENSE) at your option.
