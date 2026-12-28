# Forja Architecture (`forja/`)

> Universal GPU-resident massive simulation and reinforcement learning engine in **Rust 2024 + CUDA C++20/PTX** (runtime NVRTC compilation, optional `wgpu` draft backend) with **zero Python in the core**.

---

## 1. Design Philosophy & Reference Baseline

Forja eliminates slow host-bound simulation loops and fragmented per-layer Python/PyTorch RL scripts. Every environment, neural policy, rollout trajectory, GAE pass, Tensor Core TBPTT/PPO backward pass, and `AdamW FP32` update lives **100% inside a pre-allocated VRAM arena**, launched via persistent megakernels and CUDA Graphs.

- **Reference CPU baseline (`regua_historica`):** `180k steps/s`, `~736 kFLOPs/step` (`GRU H=64` + Actor/Critic + `4×` Curiosity Predictor MLPs, `157.3M` steps taking ~14.6 min on CPU).
- **Target & verified scaling:** **100×+ real speedup** on consumer Ampere GPUs (`25–60M steps/s` on RTX 3060, `45–110M/s` on L4, `120–350M/s` on H100/RTX 5090) running an equal-or-heavier real workload (`741.12 kFLOPs/step`), with **zero register spilling**, **bit-for-bit determinism**, **verified FP32 parity**, and **finite-difference verified Tensor Core gradients (`cos_global = 1.000000`)**.

---

## 2. Workspace Map (`forja/`)

```text
forja/
├── Cargo.toml                      # Rust 2024 workspace (resolver = "3", MIT OR Apache-2.0)
├── LICENSE                         # Dual MIT / Apache-2.0 license
├── README.md                       # Quick start & CLI reference
├── ARQUITETURA.md                  # Architecture & hardware specialization blueprint
├── BENCHMARKS.md                   # Reproducible benchmarks & head-to-head framework comparison
├── kernels/                        # Zero-dependency CUDA C++20 / inline PTX sources (compiled via NVRTC)
│   ├── include/
│   │   ├── forja_abi.h             # Strict C ABI mirrored with crates/forja-abi
│   │   ├── forja_types.cuh         # FP16/BF16/FP8 conversion & inline PTX primitives
│   │   ├── philox.cuh              # Deterministic Philox4x32-10 RNG by (seed, env, tick, lane)
│   │   ├── morton.cuh              # 2D/3D Morton Z-curve encoding & active list compaction
│   │   ├── arch_traits.cuh         # Architecture traits across sm_75 .. sm_120
│   │   ├── mma_tiles.cuh           # Zero-bank-conflict Tensor Core tiles (Swizzle XOR, fwd & bwd)
│   │   ├── gemm_tc.cuh             # Shared Large-M Tensor Core GEMM (fwd, dX via ldmatrix.trans, dW >1000 FLOP/B)
│   │   └── guard.cuh               # Fixed-order tree reductions & zero-sync NaN/Inf/KL guard
│   ├── megakernel_regua.cu         # Persistent rollout + trajectory recorder megakernel (~741 kFLOPs/step)
│   ├── treino_tbptt.cu             # Tensor Core TBPTT backward (Encoder + GRU + AC) + FP32 loss evaluator
│   ├── ppo_update.cu               # Strict FP32 GAE, advantage norm, grad reduction/clip, KL guard & AdamW
│   ├── comparacao_suites.cu        # 6 controlled competitor comparison suites (PuffeRL, Madrona, Craftax/PureJaxRL)
│   ├── lif_csr.cu                  # Sparse CSR LIF neural solver + per-instance synaptic deltas & ablation masks
│   ├── mundo_2d.cu                 # Archetype A: 2D/2.5D multi-agent worlds with Morton Z-curve
│   ├── campos_enxame.cu            # Archetype B: granular/pheromone fields + million-agent swarms
│   └── fisica_3d.cu                # Archetype C: batched 3D rigid/articulated physics + 20 B Pose export
└── crates/
    ├── forja-abi/                  # #[repr(C)] structs + universal Nucleo/Algoritmo/Experimento traits
    ├── forja-silicio/              # 23-GPU SKU table, sm_* profiles, CUDA/NVRTC loader, L2 pinning, autotuner, --planejar
    ├── forja-nucleo/               # 128 B VRAM arena, CUDA Graphs, trainer, comparison runner, CoW fork, checkpoints, wgpu draft
    ├── forja-algoritmo/            # PPO+TBPTT/GAE, GRU/LSTM/SSM, Curiosity (4-MLP/RND), Self-Play/PBT/ELO, ES/MAP-Elites, LIF CSR
    ├── forja-experimento/          # Reference benchmark + Archetypes A, B, C, D + real-time interventions
    ├── forja-gravacao/             # Pluggable native binary recorder bridge (16 B/agent/tick, 20 B/body/tick, neural graph)
    └── forja-cli/                  # `forja` binary (--bench, --treinar, --gradcheck, --comparar, --planejar, --gpu, --verificar, --gravar)
```

---

## 3. Three Universal ABIs (Strict Separation)

All Rust↔CUDA boundaries pass through `#[repr(C, align(128))]` structs mirrored between `crates/forja-abi/src/lib.rs` and `kernels/include/forja_abi.h`:

### 3.1 `Nucleo` (VRAM-Resident Runtime)
- **128 B-aligned SoA/AoSoA VRAM Arena (`float4`):** Zero `malloc`/`cuMemAlloc` inside hot loops. Environment state, FP32 GRU hidden states `h_t`, FP32 master weights, FP32 Adam moments `m`/`v`, packed low-precision inference/backward mirrors, rollout trajectories, Morton keys, and outlier ring buffers are sub-allocated from contiguous VRAM arenas.
- **Persistent Megakernels + CUDA Graphs:** Fuses `obs -> encoder -> GRU(H=64) -> actor/critic -> Philox sample -> env step -> 4× curiosity predictors -> reward` into a single persistent launch (`steps_per_launch` ticks per wave), captured in CUDA Graphs.
- **Large-M Tensor Core Training Pipeline:** Fuses TBPTT through `Encoder + GRU(H=64) + Actor/Critic` in `48 KB` swizzled SRAM with zero-atomic per-CTA gradient accumulation + fixed-order deterministic reduction, paired with `>1000 FLOP/byte` Large-M Tensor Core GEMMs (`gemm_tc.cuh`) for the 4 Curiosity Predictors and large MLPs.
- **Full Reproducibility & Introspection:** `Philox4x32-10` RNG addressed by `(seed, env_id, tick, lane)`, fixed-order block/grid reductions, Copy-on-Write (`fork_cow`) counterfactual branching, outlier ring buffer, and `BLAKE3`-verified resumable checkpoints.
- **Runtime Sanity Guard:** Atomic GPU flag checked at rollout/update boundaries; immediately aborts on `NaN/Inf` or `KL` divergence spikes.

### 3.2 `Algoritmo` (Pluggable Learning & Dynamics)
1. **PPO + TBPTT / GAE:** Strict FP32 GAE, advantage normalization, clipped surrogate, entropy bonus, value loss, global L2 gradient clipping, KL guard, and `AdamW FP32` master update.
2. **Recurrent Cores:** `GRU` (gates and `h_t` always FP32), `LSTM`, and diagonal `SSM` (S4D/Mamba-style).
3. **Intrinsic Curiosity:** `4×` MLP predictor ensemble and `RND` (*Random Network Distillation*).
4. **Populations & Evolution:** *Self-Play*, *PBT* (*Population-Based Training*) with **ELO** ratings, **ES**, and **MAP-Elites**.
5. **Sparse Biological LIF Connectome (`CSR`):** Shared immutable base CSR graph (`row_ptr`, `col_idx`, `w_base`) + per-instance sparse synaptic deltas and lesion/ablation masks, scaling to `165k+` neuron connectomes (e.g., `Janelia MaleCNS`, `CC BY 4.0`).

### 3.3 `Experimento` (Pluggable, Fast NVRTC Compilation)
Describes only world dynamics, observations, actions, rewards, and live interventions (map inversion, resource scarcity, neural ablation, hazard shock) across four universal archetypes:
- **Archetype A — 2D / 2.5D Multi-Agent Worlds:** Morton Z-curve spatial grids, resources, territories, visibility cones, and multi-agent dynamics.
- **Archetype B — Granular / Pheromone Fields & Million-Agent Swarms:** Double-buffered diffusion/evaporation fields + compact active agent lists.
- **Archetype C — Batched 3D Rigid / Articulated Physics:** Multi-body 3D dynamics, pairwise collisions, 30-ray 3D lidar, and compact `20 B/body/tick` quaternion pose export.
- **Archetype D — Sparse Biological Connectome:** Event-driven/LIF CSR neural dynamics with sensory injection, motor readout, and real-time synaptic ablation.

---

## 4. Real Silicon Specialization (`sm_75` through `sm_120`)

Each architecture compiles dedicated PTX/CUBIN artifacts controlled by `FORJA_SM` and `arch_traits.cuh`:

| Architecture | Target GPUs | Tensor Core / Async Pipeline | Memory / L2 / SRAM Strategy | Permitted Rollout Precision |
| --- | --- | --- | --- | --- |
| **`sm_75`** | T4 | Compact `mma.sync.m16n8k8`, no `cp.async` | Compact synchronous staging in 64 KB SRAM, minimal VRAM footprint | `FP16` (predictors) + `FP32` (GRU/PPO) |
| **`sm_80`** | A100 40/80GB | 4-stage `cp.async` + `mma.sync.m16n8k16`, giant persistent waves | HBM2e saturation (1.55–2.04 TB/s), up to 164 KB SRAM/SM | `BF16+FP32acc` / `TF32` / `FP16` |
| **`sm_86`** | RTX 3060 / 3080 / 3090 / A10G / A40 | L1-cached `uint4` + `cp.async` + `mma.sync.m16n8k16`, 2–3 CTAs/SM | Weights (`739 KB`) resident in L2 & swizzled SRAM, **0 B spill** | `BF16+FP32acc` / `FP16` predictors + `FP32` GRU/PPO |
| **`sm_89`** | L4 / RTX 4070–4090 / L40 / L40S / RTX 6000 Ada | `cp.async` + `mma.sync.m16n8k16` + validated `FP8 (e4m3)` inference | **L2 Residency Pinning** (`CU_ACCESS_PROPERTY_PERSISTING`) locking hot weights/maps in **48–96 MB L2** | `BF16+FP32acc`, `FP16`, validated `FP8` (never GRU/PPO) |
| **`sm_90a`** | H100 PCIe/SXM / H200 | **TMA** (`cp.async.bulk.tensor`), **`wgmma`** (strictly `M >= 64`), warp specialization | Thread Block Clusters + **DSMEM** weight sharing across cluster CTAs | `BF16+FP32acc`, `FP16`, validated `FP8` |
| **`sm_100a`** | B200 (Datacenter Blackwell) — **separate cubin** | **`tcgen05`** + TMEM (strictly `M >= 64`), 2-CTA TMA multicast | 128 MB L2 + HBM3e (8 TB/s) | `BF16`, gated `MXFP8` / `NVFP4` |
| **`sm_120`** | RTX 5070/5080/5090 / RTX PRO 6000 Blackwell — **separate cubin** | Blackwell block-scaled `mma.sync` (no datacenter-only `tcgen05`), local TMA | Pinned 48–96 MB L2 + GDDR7 (up to 1.79 TB/s) | `BF16`, `FP16`, gated `MXFP8` / `NVFP4` |

### Static 23-GPU Catalog, 2 s Autotuner & `--planejar`
- **23 SKUs** in `crates/forja-silicio/src/skus.rs` spanning Consumer/Workstation Ampere, Ada, Blackwell, and Datacenter (`T4`, `A10G`, `A40`, `L4`, `L40`, `L40S`, `A100 40/80GB`, `H100 PCIe/SXM`, `H200`, `B200`).
- **Cached 2 s autotuner (`forja/.cache/autotune.json`):** keyed by `(pci_id, sm, driver, env_hash)`, rejecting any candidate with `spill > 0` or parity failure.
- **`--planejar`:** anchors efficiency to real local hardware measurements, ranks all 23 GPUs by **`$/hour ÷ steps/s`**, and identifies when multi-GPU splitting (2×–4×) halves wall time for nearly identical total cost.

---

## 5. On-Chip Memory & Register Budget (`741.12 kFLOPs/step` Reference Network)

Every layer dimension is a multiple of 16 to align naturally with `mma.sync.m16n8k16`, `wgmma`, and `tcgen05`:
1. **2D World + Sensors (`obs = 64`):** continuous physics + target/energy dynamics + Philox noise (`~1.5 kFLOPs`, FP32).
2. **Encoder (`64 -> 64`, tanh):** `8.3 kFLOPs`.
3. **GRU (`in = 64, H = 64`, 3 gates `192`):** `W_ih (64×192) + W_hh (64×192)` with `r, z, n` and `h_t` **strictly in FP32** (`50.4 kFLOPs`).
4. **Actor + Critic (`64 -> 128 -> 128 -> 16`, 15 actions + 1 value):** FP32 accumulation + Philox categorical sampling (`54.1 kFLOPs`).
5. **`4×` Curiosity Predictor MLPs (`4 × [64 -> 256 -> 192 -> 64]`):** predict next latent state from `h_t + emb(action)` and compute FP32 MSE (`626.7 kFLOPs`).
- **Total:** **`741,120 FLOPs/step`** (`369,360` params = `1.48 MB` FP32 master, **`738.7 KB`** FP16/BF16 mirror).

### SRAM & Register Layout
- **Persistent Rollout & TBPTT CTA (`M = 64`, 8 warps = 256 threads):** `ForjaSmem48Swiz` uses exactly **`49,152 B` (48 KB)** with `Swizzle<3,2,3>` XOR addressing (`0 bank conflicts`), fitting **2 CTAs/SM** on RTX 3060 (`128 regs/thread`, **`0 bytes spill`**).
- **Large-M Tensor Core GEMM (`gemm_tc.cuh`, `BM = 128, BN = 64, BK = 32`):** **`8–12 KB`** SRAM (`3+ CTAs/SM`), L1-cached `uint4` loads, zero-transpose `dX` via `ldmatrix.m8n8.x2.trans`, and register-accumulated `dW` exceeding **`1,000 FLOP/byte`** (`0 bytes spill`).

---

## 6. Inviolable Quality Gates

1. **No `FP8/MXFP8/NVFP4`** inside GRU gates/hidden state or PPO advantage/value/AdamW updates.
2. **No `wgmma`/`tcgen05`** on unit matvecs (`H = 64`) — strictly gated on `M >= 64`.
3. **No per-layer kernel launches, no cuBLAS in persistent rollouts, no per-step CPU↔GPU sync/copy**.
4. **No `AoS` in hot loops, no shared-memory bank conflicts (XOR swizzle / stride padding), and `0 bytes` register spilling** enforced by automated JIT/`ptxas` inspection on startup.
5. **Immediate guard abort** on any `NaN/Inf` or `KL` divergence explosion.
