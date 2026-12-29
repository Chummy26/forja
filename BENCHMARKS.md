# Forja Benchmarks & Methodology

<p align="center">
  <img src="assets/benchmarks.svg" alt="Forja measured GPU performance gains on a single consumer NVIDIA RTX 3060 (12 GB, 25.5 TFLOP/s)" width="100%" />
</p>

All local measurements below were captured directly on a single consumer **NVIDIA GeForce RTX 3060 (12 GB GDDR6, `sm_86`, 28 SMs, 25.5 TFLOP/s FP16-FP32acc peak, 360 GB/s memory bandwidth, 2.2 MiB L2, Driver 13.5, NVRTC 12.6)** using hardware **CUDA Events** inside **CUDA Graphs**.

Every production kernel passed:
- **`0 bytes` register spilling** verified via CUDA JIT / `ptxas` statistics at runtime.
- **Strict `FP32`** for GRU gates/state, GAE, advantage normalization, PPO surrogate/value loss, gradient reduction/clipping, and master `AdamW` weights.
- **Active `NaN / Inf / KL` runtime guards** checked after every rollout and update.

---

## 1. Persistent Rollout & Full-Cycle Training (`forja --bench --gpu auto`)

Reference recurrent-curiosity network (`369,360` params, `741.12 kFLOPs/step` forward: `obs 64 -> Encoder 64 -> GRU H=64 [FP32 gates/state] -> Actor/Critic 128->128->16 + 4× Curiosity Predictor MLPs [64->256->192->64]`):

| Workload (Measured on RTX 3060) | Launch Config | Measured Throughput | Effective Compute | Spill / Guard | Notes |
| --- | --- | ---: | ---: | --- | --- |
| **Persistent Rollout (`fp16-prev+fp32-gru`)** | `14,336` envs × `128` steps/wave | **33.46M steps/s** (`4.70 s` / 157.3M) | **24.79 TFLOP/s** | `0 B` / `OK` | `185.9×` vs. 180k/s CPU baseline; L2 hit `99.1%` *(est.)*¹ |
| **Persistent Rollout (`bf16-fp32acc`)** | `14,336` envs × `128` steps/wave | **23.73M steps/s** (`6.63 s` / 157.3M) | **17.59 TFLOP/s** | `0 B` / `OK` | `131.9×` vs. 180k/s CPU baseline; L2 hit `99.1%` *(est.)*¹ |
| **Full Training Cycle (4× predictors 1×/rollout)** | `4,096` envs × `T=16`, 3 PPO/TBPTT epochs + GAE + AdamW (`3.51 MFLOPs/step`) | **2.17M steps/s** | **7.63 TFLOP/s** | `0 B` / `OK` | `218.2 MiB` VRAM, `KL = 0.01655` |
| **Full Training Cycle (4× predictors every epoch)** | `4,096` envs × `T=16`, 3 PPO/TBPTT epochs + GAE + AdamW (`6.99 MFLOPs/step`) | **1.31M steps/s** | **9.13 TFLOP/s** | `0 B` / `OK` | `218.2 MiB` VRAM, `KL = 0.01672` |

*¹ `L2 hit = 99.1% (est.)` is an analytical working-set estimate (`739 KB` packed weights vs. `2.2 MiB` L2 cache), **not** an Nsight Compute (`ncu`) hardware performance counter.*

---

## 2. Numerical Correctness & End-to-End Learning (`--gradcheck`, `--treinar`, `--verificar`)

### 2.1 Tensor Core Gradient Check vs. Strict FP32 Central Finite Differences (`--gradcheck`)
27 parameters sampled across every module (perturbed weights after a real rollout + GAE so PPO importance ratio `!= 1`):

| Network Block | Cosine Similarity | Max `\|g_ana - g_num\|` | Result |
| --- | ---: | ---: | --- |
| **Global (all 27 params)** | **1.000000** | `0.00001` (`rel_err = 0.0015`) | `[OK]` |
| `Encoder` (`64 -> 64`) | `0.994617` | `0.00000` | `[OK]` |
| `GRU_Wih` (`192 × 64`) | `0.999892` | `0.00000` | `[OK]` |
| `GRU_Whh` (`192 × 64`) | `0.999773` | `0.00000` | `[OK]` |
| `AC_W1_W2` (`64 -> 128 -> 128`) | `1.000000` | `0.00000` | `[OK]` |
| `AC_W3_Head` (`128 -> 16`) | `1.000000` | `0.00001` | `[OK]` |
| `Previsora_0` (`64 -> 256 -> 192 -> 64`) | `0.999978` | `0.00000` | `[OK]` |
| `Previsora_3` (`64 -> 256 -> 192 -> 64`) | `1.000000` | `0.00000` | `[OK]` |

### 2.2 Real End-to-End GPU Learning Run (`forja --treinar --atualizacoes 120 --gpu auto`)
`120` PPO updates × `4,096` envs × `T = 16` (`7.86M` steps total, `3` epochs TBPTT/PPO + `4×` Curiosity Predictors + `AdamW FP32` in **`3.37 s`** = **`2.33M steps/s`** avg, peaking at `2.51M steps/s`):

| Update | Total Steps | Throughput | Mean Reward / Step | Curiosity MSE (4× MLP) | Critic Loss | Entropy | KL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `0.07M` | `2.29M/s` | `+0.0012` | `0.01758` | `0.1958` | `2.708` (`ln 15`) | `0.00002` |
| `20` | `1.31M` | `2.51M/s` | `+0.2014` | `0.00432` | `0.2673` | `1.927` | `0.00345` |
| `60` | `3.93M` | `2.50M/s` | `+0.2388` | `0.00215` | `0.1265` | `1.367` | `0.00282` |
| `120` | `7.86M` | `2.33M/s` avg | **`+0.2441`** (`+0.2408` avg gain, **162×**) | **`0.00186`** (**9.5× drop**) | `0.1796` | `1.287` | `0.00093` |

### 2.3 Rollout Parity, Determinism & Checkpoints (`--verificar`)
- **FP32 Parity:** `bf16-fp32acc` (`cos(h) = 0.999990`, `100.0%` action agreement), `fp16-fp32acc` (`cos(h) = 1.000000`, `max|dh| = 0.00031`, `100.0%`), `fp16-prev+fp32-gru` (`cos(h) = 1.000000`, `max|dh| = 0.00031`, `100.0%`).
- **Bit-for-bit Determinism:** Verified via `BLAKE3` (`2874e977daf3eb43aaa7e2b2`).
- **Counterfactual CoW Fork & Resumable Checkpoint:** Verified (`controle = 0.2882` vs. intervention `0.2743`; `BLAKE3 = 32f871bd616d00182f80c584`).

---

## 3. Framework Comparisons (`forja --comparar --gpu auto`)

To keep every claim strictly defensible, we separate **matched-FLOP end-to-end RL training suites** (Section 3.1) from **simplified stepping microbenchmarks** (Section 3.2), and we explicitly distinguish **raw measurements on our local RTX 3060** from **theoretical same-GPU estimates**.

### 3.1 Matched-FLOP End-to-End RL Training Suites (PuffeRL, Craftax, PureJaxRL)

Each suite below executes real GPU environment steps, exact matched (or larger) neural architectures, real FP32 GAE + advantage normalization, real multi-epoch Tensor Core forward/backward (`FP32` accumulation), real `AdamW FP32` weight updates, `0 bytes spill`, and NaN/Inf guards:

| Suite | Workload & Published Reference | Published SPS (Ref. GPU) | **Forja Measured (RTX 3060)** | Effective Compute (RTX 3060) | Measured Ratio (3060 ÷ Ref. GPU) | Theoretical Estimate on Ref. GPU† *(not measured)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`craftax-classic`** | Craftax-Classic / PureJaxRL (`1.51M` params, `9×9×16 + 48 = 1344 -> 4×512 -> 18`, 4 ep PPO) | `327k/s` (RTX 4090) | **462k/s** | **16.4 TFLOP/s** (`35.44 MFLOPs/step`, **64.3%** of 3060 peak) | **1.41×** *(RTX 3060 beats RTX 4090)* | `~2.49M/s` (`~7.6×`) |
| **`purejaxrl-minatar`** | PureJaxRL MinAtar-Breakout (`12.5k` params, `2×64` MLP, 4 ep PPO) | `5.00M/s` (A100 80GB) | **15.80M/s** | **4.3 TFLOP/s** (`270 kFLOPs/step`) | **3.16×** *(RTX 3060 beats A100 80GB)* | `~89.5M/s` (`~17.9×`) |
| **`pufferl-150k`** | PuffeRL 3.0 (`148.7k` params MLP+GRU `H=128`, 3 ep TBPTT/PPO) | `3.00M/s` (RTX 5090) | **2.55M/s** | **7.5 TFLOP/s** (`2.95 MFLOPs/step`) | `0.85×` vs. 5090 *(2.13× vs. PuffeRL 2.0 on RTX 4090 `1.2M/s`)* | `~17.8M/s` (`~5.9×`) |

### 3.2 Simplified Stepping & Lidar Microbenchmarks (Inspired by Madrona — NOT Full Physics/ECS Parity)

> **Important disclosure:** The three suites below are **simplified microbenchmarks** measuring Forja's raw GPU kernel stepping and Tensor Core PPO integration overhead. They are **not** 1:1 physics or ECS equivalents of [Madrona Engine](https://madrona-engine.github.io/):
> - `grid-2d-micro*` (`forja_suite_madrona_2d_ecs` in `comparacao_suites.cu`) packs 2 agents + pot/timer/delivery into `3 × u32` and repeats a `uint4` observation block 8× to exercise `128 B/env/step` VRAM I/O — it does **not** run full Overcooked-AI ECS entities, arbitrary maps, or full recipe state machines.
> - `aabb-30ray-micro*` (`forja_suite_madrona_3d_lidar`) runs 2D `(dx, dz)` AABB collision pushes across 6 boxes (15 pairwise checks) + 30 slab-AABB lidar rays + `128 B/env/step` VRAM I/O — it does **not** implement Madrona's full 3D rigid-body rotational solver, stacking, contact manifolds, or BVH raytracing.
> - `aabb-lidar-ppo*` couples that same simplified AABB+30-ray stepping kernel to a full `2×256` MLP + FP32 GAE + 3-epoch PPO + AdamW loop (`1.87 MFLOPs/step`).

| Microbenchmark Suite | What Forja Actually Runs | **Forja Measured (RTX 3060)** | Reference Point *(different physics/ECS complexity)* | Theoretical Estimate on RTX 4090† *(not measured)* |
| --- | --- | ---: | --- | ---: |
| **`grid-2d-micro*`** | Simplified `3×u32` 2D kernel + per-step VRAM I/O (`obs[64]`, `act`, `rew`, `done`) | **1,198.46M steps/s** | Full Madrona Overcooked-AI ECS: `~40M/s` (RTX 4090) | `~3.36B/s` *(non-linear in practice)* |
| **`aabb-30ray-micro*`** | Simplified 2D AABB (6 boxes, 15 pairs) + 30 slab rays + per-step VRAM `obs[64]` | **163.45M steps/s** | Full Madrona 3D Rigid + BVH Hide & Seek: `~2.0M/s` (RTX 4090) | `~878.5M/s` *(non-linear in practice)* |
| **`aabb-lidar-ppo*`** | Simplified AABB + 30-ray kernel + **real `2×256` MLP + GAE + 3 ep PPO + AdamW (`9.8 TFLOP/s`)** | **5.23M steps/s** | Full Madrona 3D + PyTorch PPO: `~500k/s` (RTX 4090) | `~28.1M/s` |

*† **Theoretical estimates only (NOT measured on RTX 4090, RTX 5090, or A100):** analytical projections from `crates/forja-nucleo/src/comparacao.rs` (`min(0.70*r_tflops + 0.30*r_bw, 0.85*r_tflops)` for compute-bound RL training; `min(r_tflops, r_bw)` for stepping). Real hardware scaling—especially on stepping workloads—is non-linear in TFLOP/s and memory bandwidth. Always treat the **Forja Measured (RTX 3060)** column as the primary empirical result.*

---

## 4. Reproduce Every Number Locally

```bash
cd forja
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p forja-cli

./target/release/forja --bench --gpu auto
./target/release/forja --gradcheck --gpu auto
./target/release/forja --treinar --atualizacoes 120 --gpu auto
./target/release/forja --comparar --gpu auto
./target/release/forja --planejar
./target/release/forja --verificar --gpu auto
```
